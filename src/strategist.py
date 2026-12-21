"""Zero-API-key What-If AI Strategist with strict separation of math and language."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

try:
    from src.optimizer import (
        CHANNEL_LABELS,
        CHANNELS,
        compare_scenarios,
        optimize_budget,
        simulate_allocation,
    )
except ImportError:  # pragma: no cover - fallback when src/ is directly on sys.path
    from optimizer import (
        CHANNEL_LABELS,
        CHANNELS,
        compare_scenarios,
        optimize_budget,
        simulate_allocation,
    )

QUICK_PROMPTS: list[str] = [
    "Cut Direct Mail by 20% and shift to Paid Search",
    "Optimize my current budget",
    "Increase total budget by 15%",
    "Which channel is most saturated?",
    "Compare TV vs Paid Social",
]

# Aliases sorted longest-first during matching to avoid partial collisions.
_CHANNEL_ALIASES: dict[str, str] = {
    "paid search (sem)": "sem",
    "tv / traditional video": "vidtr",
    "print / newspaper": "nsp",
    "radio / audio": "audtr",
    "traditional video": "vidtr",
    "traditional audio": "audtr",
    "online display": "on",
    "in-store media": "inst",
    "in store media": "inst",
    "direct mail": "dm",
    "paid search": "sem",
    "paid social": "so",
    "social media": "so",
    "in-store": "inst",
    "instore": "inst",
    "newspaper": "nsp",
    "television": "vidtr",
    "display": "on",
    "online": "on",
    "search": "sem",
    "google": "sem",
    "sem": "sem",
    "ppc": "sem",
    "print": "nsp",
    "nsp": "nsp",
    "mail": "dm",
    "dm": "dm",
    "video": "vidtr",
    "vidtr": "vidtr",
    "tv": "vidtr",
    "radio": "audtr",
    "audio": "audtr",
    "audtr": "audtr",
    "social": "so",
    "meta": "so",
    "facebook": "so",
    "instagram": "so",
    "so": "so",
    "inst": "inst",
}

_SORTED_ALIASES = sorted(_CHANNEL_ALIASES.keys(), key=len, reverse=True)
_ALIAS_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(alias) for alias in _SORTED_ALIASES) + r")\b",
    flags=re.IGNORECASE,
)


def _fmt_usd(value: float, signed: bool = False) -> str:
    if signed:
        sign = "+" if value >= 0 else "-"
        return f"{sign}${abs(value):,.0f}"
    return f"${value:,.0f}"


def _fmt_pct(value: float, signed: bool = False, decimals: int = 1) -> str:
    if signed:
        return f"{value:+.{decimals}f}%"
    return f"{value:.{decimals}f}%"


def _channel_label(summary: dict[str, Any], channel: str) -> str:
    labels = summary.get("channel_labels", CHANNEL_LABELS)
    return str(labels.get(channel, CHANNEL_LABELS.get(channel, channel)))


def _current_spend_map(summary: dict[str, Any]) -> dict[str, float]:
    channels = list(summary.get("channels", CHANNELS))
    raw = summary.get("current_weekly_spend", {})
    return {ch: max(0.0, float(raw.get(ch, 0.0))) for ch in channels}


def _find_channels_in_order(text: str, unique: bool = True) -> list[str]:
    """Return canonical channel names in the order they appear in text."""
    seen: list[str] = []
    for match in _ALIAS_PATTERN.finditer(text):
        canonical = _CHANNEL_ALIASES[match.group(1).lower()]
        if not unique or canonical not in seen:
            seen.append(canonical)
    return seen


def _parse_money(text: str) -> float | None:
    """Parse dollar/magnitude strings like '$10,000', '$10k', '100k', '$1.2m'."""
    match = re.search(
        r"\$\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kKmM])?\b"
        r"|\b(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*([kKmM])\b",
        text,
    )
    if not match:
        return None
    raw_num = match.group(1) or match.group(3)
    suffix = (match.group(2) or match.group(4) or "").lower()
    value = float(raw_num.replace(",", ""))
    if suffix == "k":
        value *= 1_000.0
    elif suffix == "m":
        value *= 1_000_000.0
    return value


def _parse_percent(text: str) -> float | None:
    """Parse signed percentage values like '20%', '-50%', or '15 pct'."""
    match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:%|pct\b|percent\b)", text, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def _build_delta_ci_line(ci_low: float | None, ci_high: float | None) -> str:
    if ci_low is None or ci_high is None:
        return ""
    return f" (90% CI: {_fmt_usd(ci_low, signed=True)} to {_fmt_usd(ci_high, signed=True)})"


def _handle_reallocation(
    query: str,
    summary: dict[str, Any],
    posterior: dict[str, Any] | None,
) -> dict[str, Any] | None:
    q = query.lower()
    current = _current_spend_map(summary)
    raw_channels = _find_channels_in_order(query, unique=False)
    channels_found = _find_channels_in_order(query, unique=True)

    shift_keywords = ("shift", "move", "transfer", "reallocate", "redirect", "to ")
    cut_keywords = ("cut", "reduce", "decrease", "drop", "trim", "lower", "slash", "take")
    inc_keywords = ("increase", "raise", "boost", "add", "grow", "bump", "up ")

    is_shift = any(k in q for k in shift_keywords) and len(raw_channels) >= 2
    is_cut = any(k in q for k in cut_keywords)
    is_inc = any(k in q for k in inc_keywords)

    # Ignore global budget scaling phrased as "increase total budget by 15%".
    if ("total budget" in q or "overall budget" in q or "total spend" in q) and not channels_found:
        return None
    if not channels_found or not (is_shift or is_cut or is_inc):
        return None

    # Guard against same-channel shift ("cut Direct Mail by 20% and shift to Direct Mail")
    if is_shift and raw_channels[0] == raw_channels[1]:
        comparison = compare_scenarios(summary, current, dict(current), posterior=posterior)
        lbl = _channel_label(summary, raw_channels[0])
        return {
            "intent": "reallocation",
            "query": query,
            "memo_markdown": (
                f"### No-Op Reallocation\n\n"
                f"Source and destination channels are both **{lbl}**, so net spend and revenue remain unchanged.\n"
                f"Specify two distinct channels (e.g., *\"Cut {lbl} by 20% and shift to Paid Search\"*)."
            ),
            "simulation": comparison,
            "assumptions": ["Source and destination channel matched; no spend was altered."],
            "recommendations": [f"Pick a different destination channel to reallocate budget from {lbl}."],
        }

    pct = _parse_percent(query)
    amount = _parse_money(query)

    # Handle phrasing like "Reduce TV 15%" without explicit '%'.
    if pct is None and amount is None:
        bare_num = re.search(r"\b(\d+(?:\.\d+)?)\b", query)
        if bare_num and float(bare_num.group(1)) <= 100.0:
            pct = float(bare_num.group(1))

    if pct is None and amount is None:
        return None

    proposed = dict(current)
    assumptions: list[str] = [
        "Revenue response uses posterior mean adstock and logistic saturation parameters.",
        "Weekly spend change is evaluated at steady state.",
    ]

    if is_shift and len(channels_found) >= 2:
        src, dst = channels_found[0], channels_found[1]
        if amount is not None:
            shift_dollars = min(amount, current[src])
            if shift_dollars < amount:
                assumptions.append(
                    f"Requested shift {_fmt_usd(amount)} exceeded {_channel_label(summary, src)} spend; capped at {_fmt_usd(shift_dollars)}."
                )
        else:
            ratio = min(1.0, max(0.0, (pct or 0.0) / 100.0))
            shift_dollars = current[src] * ratio
        proposed[src] = max(0.0, current[src] - shift_dollars)
        proposed[dst] = current[dst] + shift_dollars
        action_summary = (
            f"Shift **{_fmt_usd(shift_dollars)}/wk** from "
            f"**{_channel_label(summary, src)}** to **{_channel_label(summary, dst)}** "
            f"(budget-neutral reallocation)."
        )
    elif is_cut:
        target_ch = channels_found[0]
        if amount is not None:
            cut_dollars = min(amount, current[target_ch])
        else:
            ratio = min(1.0, max(0.0, (pct or 0.0) / 100.0))
            cut_dollars = current[target_ch] * ratio
        proposed[target_ch] = max(0.0, current[target_ch] - cut_dollars)
        action_summary = (
            f"Reduce **{_channel_label(summary, target_ch)}** by **{_fmt_usd(cut_dollars)}/wk** "
            f"(from {_fmt_usd(current[target_ch])} to {_fmt_usd(proposed[target_ch])})."
        )
    else:
        target_ch = channels_found[0]
        if amount is not None:
            add_dollars = amount
        else:
            ratio = max(0.0, (pct or 0.0) / 100.0)
            add_dollars = current[target_ch] * ratio
        proposed[target_ch] = current[target_ch] + add_dollars
        action_summary = (
            f"Increase **{_channel_label(summary, target_ch)}** by **{_fmt_usd(add_dollars)}/wk** "
            f"(from {_fmt_usd(current[target_ch])} to {_fmt_usd(proposed[target_ch])})."
        )

    comparison = compare_scenarios(summary, current, proposed, posterior=posterior)
    delta_rev = comparison["total_delta_revenue"]
    delta_spend = comparison["total_delta_spend"]
    ci_text = _build_delta_ci_line(comparison["ci_low_delta"], comparison["ci_high_delta"])

    rows = []
    for ch in summary.get("channels", CHANNELS):
        ds = comparison["delta_spend_by_channel"][ch]
        dr = comparison["delta_revenue_by_channel"][ch]
        if abs(ds) > 1e-6 or abs(dr) > 1e-6:
            rows.append(
                f"| {_channel_label(summary, ch)} | {_fmt_usd(current[ch])} | {_fmt_usd(proposed[ch])} | "
                f"{_fmt_usd(ds, signed=True)} | {_fmt_usd(dr, signed=True)} |"
            )

    table = (
        "| Channel | Current Spend | Proposed Spend | Δ Spend | Δ Revenue |\n"
        "| --- | ---: | ---: | ---: | ---: |\n" + "\n".join(rows)
    )

    memo = (
        f"### What-If Reallocation Analysis\n\n"
        f"{action_summary}\n\n"
        f"- **Net Spend Change:** {_fmt_usd(delta_spend, signed=True)}/wk\n"
        f"- **Expected Incremental Revenue Change:** {_fmt_usd(delta_rev, signed=True)}/wk "
        f"({_fmt_pct(comparison['lift_pct'], signed=True)}){ci_text}\n"
        f"- **Overall Media ROAS:** {comparison['current_sim']['overall_roas']:.2f}x → "
        f"{comparison['proposed_sim']['overall_roas']:.2f}x\n\n"
        f"{table}"
    )

    recommendations = []
    if delta_rev > 0:
        recommendations.append(
            f"Proposed change is projected to add {_fmt_usd(delta_rev)}/wk in incremental revenue; monitor marginal ROAS after 2–3 weeks of ramp."
        )
    else:
        recommendations.append(
            f"Proposed change reduces projected revenue by {_fmt_usd(abs(delta_rev))}/wk; consider running the constrained optimizer to find a higher-return shift."
        )

    best_m_ch = max(
        comparison["proposed_sim"]["channels"].items(),
        key=lambda kv: kv[1]["marginal_roas"],
    )[0]
    recommendations.append(
        f"Highest marginal ROAS after this move is {_channel_label(summary, best_m_ch)} "
        f"({comparison['proposed_sim']['channels'][best_m_ch]['marginal_roas']:.2f}x)."
    )

    return {
        "intent": "reallocation",
        "query": query,
        "memo_markdown": memo,
        "simulation": comparison,
        "assumptions": assumptions,
        "recommendations": recommendations,
    }


def _handle_budget_scaling(
    query: str,
    summary: dict[str, Any],
    posterior: dict[str, Any] | None,
) -> dict[str, Any] | None:
    q = query.lower()
    mentions_budget = any(
        phrase in q for phrase in ("total budget", "overall budget", "total spend", "set budget", "scale budget", "budget to", "budget by")
    )
    if not mentions_budget:
        return None
    if "optimize" in q or "how should i allocate" in q or "best allocation" in q:
        return None

    current = _current_spend_map(summary)
    cur_total = sum(current.values())
    if cur_total <= 0:
        return None

    pct = _parse_percent(query)
    amount = _parse_money(query)

    if any(k in q for k in ("set ", "scale to", "to $", "budget of")) and amount is not None:
        new_total = max(0.0, amount)
        desc = f"Set total weekly budget to **{_fmt_usd(new_total)}**."
    elif pct is not None:
        is_cut = any(k in q for k in ("cut", "reduce", "decrease", "lower", "drop", "trim"))
        signed_pct = pct if pct < 0 else (-pct if is_cut else pct)
        new_total = max(0.0, cur_total * (1.0 + signed_pct / 100.0))
        verb = "Decrease" if signed_pct < 0 else "Increase"
        desc = f"{verb} total weekly budget by **{abs(signed_pct):.1f}%** (from {_fmt_usd(cur_total)} to {_fmt_usd(new_total)})."
    elif amount is not None:
        is_cut = any(k in q for k in ("cut", "reduce", "decrease", "lower", "drop", "trim"))
        new_total = max(0.0, cur_total - amount if is_cut else cur_total + amount)
        desc = f"Adjust total weekly budget to **{_fmt_usd(new_total)}**."
    else:
        return None

    scale = new_total / cur_total
    proposed = {ch: val * scale for ch, val in current.items()}
    comparison = compare_scenarios(summary, current, proposed, posterior=posterior)
    ci_text = _build_delta_ci_line(comparison["ci_low_delta"], comparison["ci_high_delta"])

    memo = (
        f"### Total Budget Scaling Analysis\n\n"
        f"{desc} Proportional scaling applied across all channels:\n\n"
        f"- **Current Weekly Budget:** {_fmt_usd(cur_total)} → **Proposed:** {_fmt_usd(new_total)} "
        f"({_fmt_usd(comparison['total_delta_spend'], signed=True)})\n"
        f"- **Projected Incremental Revenue:** {_fmt_usd(comparison['current_sim']['total_revenue'])} → "
        f"{_fmt_usd(comparison['proposed_sim']['total_revenue'])} "
        f"({_fmt_usd(comparison['total_delta_revenue'], signed=True)}, {_fmt_pct(comparison['lift_pct'], signed=True)}){ci_text}\n"
        f"- **Overall Media ROAS:** {comparison['current_sim']['overall_roas']:.2f}x → "
        f"{comparison['proposed_sim']['overall_roas']:.2f}x\n\n"
        f"*Note:* Proportional scaling preserves current mix weights. Running constrained optimization at {_fmt_usd(new_total)} typically captures additional lift by favoring less saturated channels."
    )

    return {
        "intent": "budget_scaling",
        "query": query,
        "memo_markdown": memo,
        "simulation": comparison,
        "assumptions": [
            "Budget scaled proportionally across existing channels to isolate the scale effect.",
            "Steady-state weekly revenue response computed from posterior mean parameters.",
        ],
        "recommendations": [
            f"Run *\"How should I allocate {_fmt_usd(new_total)}?\"* to test whether shifting mix beats proportional scaling.",
            "Watch channels above 80% saturation, where incremental dollars deliver diminishing marginal returns.",
        ],
    }


def _handle_optimization(
    query: str,
    summary: dict[str, Any],
    posterior: dict[str, Any] | None,
) -> dict[str, Any] | None:
    q = query.lower()
    opt_keywords = (
        "optimize",
        "optimise",
        "optimal",
        "best allocation",
        "how should i allocate",
        "recommend budget",
        "maximize",
        "maximise",
    )
    if not any(k in q for k in opt_keywords):
        return None

    current = _current_spend_map(summary)
    cur_total = sum(current.values())
    parsed_budget = _parse_money(query)
    target_budget = parsed_budget if (parsed_budget is not None and parsed_budget > 0) else cur_total

    opt = optimize_budget(summary, total_budget=target_budget, posterior=posterior)
    ci_text = _build_delta_ci_line(opt["lift_ci_low"], opt["lift_ci_high"])

    rows = []
    for ch in summary.get("channels", CHANNELS):
        cur_s = opt["current_allocation"][ch]
        opt_s = opt["optimal_allocation"][ch]
        diff = opt_s - cur_s
        m_roas = opt["optimal_sim"]["channels"][ch]["marginal_roas"]
        sat = opt["optimal_sim"]["channels"][ch]["saturation_pct"]
        rows.append(
            f"| {_channel_label(summary, ch)} | {_fmt_usd(cur_s)} | {_fmt_usd(opt_s)} | "
            f"{_fmt_usd(diff, signed=True)} | {m_roas:.2f}x | {sat:.0f}% |"
        )

    table = (
        "| Channel | Current | Optimal | Δ Spend | Post-Opt Marginal ROAS | Saturation |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(rows)
    )

    memo = (
        f"### Constrained Budget Optimization\n\n"
        f"Optimized **{_fmt_usd(target_budget)}/wk** using SLSQP subject to per-channel guardrails (±50% of current spend unless adjusted for feasibility).\n\n"
        f"- **Projected Incremental Revenue Lift:** {_fmt_usd(opt['delta_revenue'], signed=True)}/wk "
        f"({_fmt_pct(opt['lift_pct'], signed=True)}){ci_text}\n"
        f"- **Overall Media ROAS:** {opt['current_sim']['overall_roas']:.2f}x → "
        f"{opt['optimal_sim']['overall_roas']:.2f}x\n"
        f"- **Solver Status:** {'Converged' if opt['success'] else opt['message']}\n\n"
        f"{table}"
    )

    assumptions = [
        "Optimization maximizes expected weekly incremental media revenue from posterior mean parameters.",
        "Default guardrails constrain each channel within 50%–150% of current weekly spend.",
    ]
    if opt["bounds_adjusted"]:
        assumptions.append("Channel bounds were automatically relaxed to keep the target budget feasible.")

    sorted_deltas = sorted(
        summary.get("channels", CHANNELS),
        key=lambda ch: opt["optimal_allocation"][ch] - opt["current_allocation"][ch],
        reverse=True,
    )
    top_inc = sorted_deltas[0]
    top_dec = sorted_deltas[-1]

    recommendations = [
        f"Largest reallocation opportunity: increase {_channel_label(summary, top_inc)} by {_fmt_usd(opt['optimal_allocation'][top_inc] - opt['current_allocation'][top_inc], signed=True)}/wk.",
        f"Primary funding source: adjust {_channel_label(summary, top_dec)} by {_fmt_usd(opt['optimal_allocation'][top_dec] - opt['current_allocation'][top_dec], signed=True)}/wk.",
    ]

    return {
        "intent": "optimization",
        "query": query,
        "memo_markdown": memo,
        "simulation": opt,
        "assumptions": assumptions,
        "recommendations": recommendations,
    }


def _handle_diagnostic(
    query: str,
    summary: dict[str, Any],
    posterior: dict[str, Any] | None,
) -> dict[str, Any]:
    q = query.lower()
    channels = list(summary.get("channels", CHANNELS))
    current = _current_spend_map(summary)
    cur_sim = simulate_allocation(summary, current, posterior=posterior)
    found = _find_channels_in_order(query)

    # Sub-case 1: Head-to-head comparison ("Compare Meta vs YouTube").
    if ("compare" in q or " vs " in q or "versus" in q) and len(found) >= 2:
        a, b = found[0], found[1]
        ca, cb = cur_sim["channels"][a], cur_sim["channels"][b]
        memo = (
            f"### Channel Comparison: {ca['label']} vs {cb['label']}\n\n"
            f"| Metric | {ca['label']} | {cb['label']} |\n"
            f"| --- | ---: | ---: |\n"
            f"| Current Weekly Spend | {_fmt_usd(ca['spend'])} | {_fmt_usd(cb['spend'])} |\n"
            f"| Expected Weekly Revenue | {_fmt_usd(ca['revenue'])} | {_fmt_usd(cb['revenue'])} |\n"
            f"| Average ROAS | {ca['avg_roas']:.2f}x | {cb['avg_roas']:.2f}x |\n"
            f"| Marginal ROAS | {ca['marginal_roas']:.2f}x | {cb['marginal_roas']:.2f}x |\n"
            f"| Saturation Level | {ca['saturation_pct']:.1f}% | {cb['saturation_pct']:.1f}% |"
        )
        winner_m = ca if ca["marginal_roas"] >= cb["marginal_roas"] else cb
        return {
            "intent": "diagnostic",
            "query": query,
            "memo_markdown": memo,
            "simulation": cur_sim,
            "assumptions": ["Metrics evaluated at current weekly spend using posterior mean parameters."],
            "recommendations": [
                f"For the next incremental dollar, **{winner_m['label']}** leads on marginal ROAS ({winner_m['marginal_roas']:.2f}x)."
            ],
        }

    # Sub-case 2: Model accuracy / diagnostics / validation.
    if any(k in q for k in ("accurate", "accuracy", "validat", "diagnostic", "r2", "r^2", "mape", "rmse", "converg", "rhat", "ground truth", "recovery")):
        val = summary.get("validation", {})
        diag = summary.get("diagnostics", {})
        lines = ["### Model Accuracy & Diagnostics\n"]
        if val:
            if "baseline_test_mape" in val and "mmm_test_mape" in val:
                lines.append("| Metric (26-Week Holdout) | RidgeCV Baseline | Bayesian MMM |")
                lines.append("| --- | ---: | ---: |")
                lines.append(f"| MAPE | {val['baseline_test_mape']:.2f}% | **{val['mmm_test_mape']:.2f}%** |")
                lines.append(f"| RMSE | {_fmt_usd(val['baseline_test_rmse'])} | **{_fmt_usd(val['mmm_test_rmse'])}** |")
                lines.append(f"| R² | {val['baseline_test_r2']:.4f} | **{val['mmm_test_r2']:.4f}** |")
            else:
                lines.append("**Out-of-Sample / Validation Metrics:**")
                for k, v in val.items():
                    if isinstance(v, float):
                        lines.append(f"- `{k}`: {v:.4f}")
                    elif isinstance(v, (int, str)):
                        lines.append(f"- `{k}`: {v}")
        if diag:
            r_hat = diag.get("r_hat_max", diag.get("max_rhat"))
            ess = diag.get("ess_min")
            div = diag.get("divergences")
            lines.append("\n**MCMC / Inference Diagnostics:**")
            if r_hat is not None:
                lines.append(f"- Max R-hat: **{r_hat}** (target < 1.01)")
            if ess is not None:
                lines.append(f"- Min Bulk ESS: **{ess:,.1f}**")
            if div is not None:
                lines.append(f"- Divergences: **{div}**")
        if len(lines) == 1:
            lines.append("Validation and diagnostic metrics are not populated in the current summary artifact.")
        return {
            "intent": "diagnostic",
            "query": query,
            "memo_markdown": "\n".join(lines),
            "simulation": cur_sim,
            "assumptions": ["Metrics are read directly from artifacts/mmm_summary.json."],
            "recommendations": ["Confirm R-hat values remain close to 1.00 before acting on large budget shifts."],
        }

    # Sub-case 3: Saturation ranking.
    if "saturat" in q or "diminishing" in q:
        ranked = sorted(channels, key=lambda ch: cur_sim["channels"][ch]["saturation_pct"], reverse=True)
        rows = [
            f"| {cur_sim['channels'][ch]['label']} | {_fmt_usd(cur_sim['channels'][ch]['spend'])} | "
            f"{cur_sim['channels'][ch]['saturation_pct']:.1f}% | {cur_sim['channels'][ch]['marginal_roas']:.2f}x |"
            for ch in ranked
        ]
        top_ch = cur_sim["channels"][ranked[0]]
        bot_ch = cur_sim["channels"][ranked[-1]]
        memo = (
            f"### Channel Saturation Ranking\n\n"
            f"**{top_ch['label']}** is the most saturated channel at **{top_ch['saturation_pct']:.1f}%** "
            f"(marginal ROAS: **{top_ch['marginal_roas']:.2f}x**), while **{bot_ch['label']}** has the most headroom "
            f"at **{bot_ch['saturation_pct']:.1f}%** (marginal ROAS: **{bot_ch['marginal_roas']:.2f}x**).\n\n"
            f"| Channel | Weekly Spend | Saturation | Marginal ROAS |\n"
            f"| --- | ---: | ---: | ---: |\n" + "\n".join(rows)
        )
        return {
            "intent": "diagnostic",
            "query": query,
            "memo_markdown": memo,
            "simulation": cur_sim,
            "assumptions": ["Saturation percentage measures position along the logistic response curve at current spend."],
            "recommendations": [
                f"Consider shifting marginal budget away from {top_ch['label']} toward {bot_ch['label']} to capture less saturated returns."
            ],
        }

    # Sub-case 4: Marginal / Average ROAS ranking (default diagnostic summary).
    ranked = sorted(channels, key=lambda ch: cur_sim["channels"][ch]["marginal_roas"], reverse=True)
    rows = [
        f"| {cur_sim['channels'][ch]['label']} | {_fmt_usd(cur_sim['channels'][ch]['spend'])} | "
        f"{cur_sim['channels'][ch]['avg_roas']:.2f}x | {cur_sim['channels'][ch]['marginal_roas']:.2f}x | "
        f"{cur_sim['channels'][ch]['saturation_pct']:.1f}% |"
        for ch in ranked
    ]
    best = cur_sim["channels"][ranked[0]]
    memo = (
        f"### Channel Efficiency Overview (Marginal ROAS)\n\n"
        f"**{best['label']}** currently offers the highest marginal ROAS at **{best['marginal_roas']:.2f}x** "
        f"(average ROAS: {best['avg_roas']:.2f}x, saturation: {best['saturation_pct']:.1f}%).\n\n"
        f"| Channel | Weekly Spend | Avg ROAS | Marginal ROAS | Saturation |\n"
        f"| --- | ---: | ---: | ---: | ---: |\n" + "\n".join(rows)
    )
    return {
        "intent": "diagnostic",
        "query": query,
        "memo_markdown": memo,
        "simulation": cur_sim,
        "assumptions": ["All values computed directly from current weekly spend and posterior mean parameters."],
        "recommendations": [
            f"Prioritize incremental test spend in **{best['label']}**, or ask *\"Optimize my current budget\"* for a full constrained plan."
        ],
    }


def is_ollama_available(base_url: str = "http://localhost:11434", timeout: float = 1.5) -> bool:
    """Return True if a local Ollama server responds promptly."""
    url = base_url.rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _polish_with_ollama(
    query: str,
    det_result: dict[str, Any],
    model: str,
    base_url: str,
    timeout: float,
) -> str | None:
    """Ask local Ollama to rewrite the verified deterministic analysis without altering numbers."""
    url = base_url.rstrip("/") + "/api/chat"
    verified_payload = {
        "intent": det_result["intent"],
        "query": query,
        "verified_memo": det_result["memo_markdown"],
        "assumptions": det_result["assumptions"],
        "recommendations": det_result["recommendations"],
    }
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a marketing mix modeling executive strategist. "
                    "Rewrite the provided verified analysis as a concise executive memo in Markdown. "
                    "CRITICAL: Do NOT invent, alter, round differently, or omit any numerical figures. "
                    "Every number must come strictly from the provided verified JSON."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(verified_payload),
            },
        ],
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data.get("message", {}).get("content", "")
            return content.strip() if content and content.strip() else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def answer_query(
    query: str,
    summary: dict[str, Any],
    posterior: dict[str, Any] | None = None,
    backend: str = "deterministic",
    ollama_model: str = "qwen2.5:3b",
    ollama_url: str = "http://localhost:11434",
    ollama_timeout: float = 8.0,
) -> dict[str, Any]:
    """Answer a natural-language MMM strategy query with verified math and optional local LLM prose."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        cleaned_query = QUICK_PROMPTS[1]

    det_result = (
        _handle_reallocation(cleaned_query, summary, posterior)
        or _handle_budget_scaling(cleaned_query, summary, posterior)
        or _handle_optimization(cleaned_query, summary, posterior)
        or _handle_diagnostic(cleaned_query, summary, posterior)
    )

    backend_used = "deterministic"
    memo_markdown = det_result["memo_markdown"]

    if backend == "ollama":
        polished = _polish_with_ollama(
            query=cleaned_query,
            det_result=det_result,
            model=ollama_model,
            base_url=ollama_url,
            timeout=ollama_timeout,
        )
        if polished:
            memo_markdown = polished
            backend_used = f"ollama ({ollama_model})"
        else:
            backend_used = "deterministic (ollama unavailable — fallback)"

    return {
        "intent": det_result["intent"],
        "query": cleaned_query,
        "backend_used": backend_used,
        "memo_markdown": memo_markdown,
        "simulation": det_result["simulation"],
        "assumptions": det_result["assumptions"],
        "recommendations": det_result["recommendations"],
    }


run_strategist = answer_query
