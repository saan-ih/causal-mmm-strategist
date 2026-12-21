"""Budget simulation, constrained optimization, and scenario comparison for Causal MMM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

try:
    from src.transforms import (
        CHANNEL_LABELS,
        CHANNELS,
        channel_response,
        marginal_roas,
        saturation_level_pct,
    )
except ImportError:  # pragma: no cover - fallback when src/ is directly on sys.path
    from transforms import (
        CHANNEL_LABELS,
        CHANNELS,
        channel_response,
        marginal_roas,
        saturation_level_pct,
    )

DEFAULT_SUMMARY_PATH = Path("artifacts/mmm_summary.json")
DEFAULT_POSTERIOR_PATH = Path("artifacts/posterior_draws.npz")


def load_summary(path: str | Path = DEFAULT_SUMMARY_PATH) -> dict[str, Any]:
    """Load the serialized MMM summary artifact."""
    summary_path = Path(path)
    with summary_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_posterior(path: str | Path = DEFAULT_POSTERIOR_PATH) -> dict[str, Any] | None:
    """Load posterior draws from NPZ if present, otherwise return None."""
    posterior_path = Path(path)
    if not posterior_path.exists():
        return None

    with np.load(posterior_path, allow_pickle=True) as data:
        channels_raw = data["channels"]
        channels = [
            c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c)
            for c in channels_raw.tolist()
        ]
        revenue_scale = float(np.asarray(data["revenue_scale"]).reshape(-1)[0])
        return {
            "beta": np.asarray(data["beta"], dtype=float),
            "lam": np.asarray(data["lam"], dtype=float),
            "alpha": np.asarray(data["alpha"], dtype=float),
            "channels": channels,
            "spend_scales": np.asarray(data["spend_scales"], dtype=float),
            "revenue_scale": revenue_scale,
        }


def _get_channels(summary: dict[str, Any]) -> list[str]:
    return list(summary.get("channels", CHANNELS))


def _get_channel_label(summary: dict[str, Any], channel: str) -> str:
    labels = summary.get("channel_labels", CHANNEL_LABELS)
    return str(labels.get(channel, CHANNEL_LABELS.get(channel, channel)))


def _get_channel_params(summary: dict[str, Any], channel: str) -> tuple[float, float, float]:
    params = summary["channel_params"][channel]
    return (
        float(params["beta_mean"]),
        float(params["lam_mean"]),
        float(params["spend_scale"]),
    )


def _get_current_spend(summary: dict[str, Any], channels: list[str]) -> dict[str, float]:
    current = summary.get("current_weekly_spend", {})
    return {ch: max(0.0, float(current.get(ch, 0.0))) for ch in channels}


def _posterior_channel_revenues(
    channels: list[str],
    allocation: dict[str, float],
    posterior: dict[str, Any] | None,
) -> dict[str, np.ndarray] | None:
    if posterior is None:
        return None

    post_channels: list[str] = list(posterior["channels"])
    idx_map = {ch: i for i, ch in enumerate(post_channels)}
    beta = np.asarray(posterior["beta"], dtype=float)
    lam = np.asarray(posterior["lam"], dtype=float)
    spend_scales = np.asarray(posterior["spend_scales"], dtype=float)
    rev_scale = float(posterior["revenue_scale"])

    per_channel: dict[str, np.ndarray] = {}
    for ch in channels:
        if ch not in idx_map:
            return None
        i = idx_map[ch]
        spend_vec = np.full(beta.shape[0], max(0.0, float(allocation.get(ch, 0.0))), dtype=float)
        rev_draws = channel_response(spend_vec, beta[:, i], lam[:, i], spend_scales[i], rev_scale)
        per_channel[ch] = np.asarray(rev_draws, dtype=float)
    return per_channel


def simulate_allocation(
    summary: dict[str, Any],
    allocation: dict[str, float],
    posterior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate expected weekly incremental media revenue for a spend allocation."""
    channels = _get_channels(summary)
    revenue_scale = float(summary["revenue_scale"])
    clean_alloc = {ch: max(0.0, float(allocation.get(ch, 0.0))) for ch in channels}

    per_channel_draws = _posterior_channel_revenues(channels, clean_alloc, posterior)
    has_posterior = per_channel_draws is not None

    channel_results: dict[str, dict[str, Any]] = {}
    total_spend = sum(clean_alloc.values())
    total_revenue = 0.0

    for ch in channels:
        spend = clean_alloc[ch]
        beta, lam, spend_scale = _get_channel_params(summary, ch)
        rev = float(channel_response(spend, beta, lam, spend_scale, revenue_scale))
        avg_roas = (rev / spend) if spend > 0.0 else 0.0
        m_roas = float(marginal_roas(spend, beta, lam, spend_scale, revenue_scale))
        sat_pct = float(saturation_level_pct(spend, lam, spend_scale))
        total_revenue += rev

        ci_low_ch: float | None = None
        ci_high_ch: float | None = None
        if has_posterior and per_channel_draws is not None:
            ch_draws = per_channel_draws[ch]
            ci_low_ch = float(np.percentile(ch_draws, 5))
            ci_high_ch = float(np.percentile(ch_draws, 95))

        channel_results[ch] = {
            "label": _get_channel_label(summary, ch),
            "spend": spend,
            "spend_share": (spend / total_spend) if total_spend > 0.0 else 0.0,
            "revenue": rev,
            "avg_roas": avg_roas,
            "marginal_roas": m_roas,
            "saturation_pct": sat_pct,
            "ci_low": ci_low_ch,
            "ci_high": ci_high_ch,
        }

    for ch in channels:
        rev = channel_results[ch]["revenue"]
        channel_results[ch]["revenue_share"] = (rev / total_revenue) if total_revenue > 0.0 else 0.0

    total_ci_low: float | None = None
    total_ci_high: float | None = None
    if has_posterior and per_channel_draws is not None:
        total_draws = np.zeros_like(next(iter(per_channel_draws.values())), dtype=float)
        for ch in channels:
            total_draws = total_draws + per_channel_draws[ch]
        total_ci_low = float(np.percentile(total_draws, 5))
        total_ci_high = float(np.percentile(total_draws, 95))

    overall_roas = (total_revenue / total_spend) if total_spend > 0.0 else 0.0

    return {
        "allocation": clean_alloc,
        "total_spend": float(total_spend),
        "total_revenue": float(total_revenue),
        "overall_roas": float(overall_roas),
        "ci_low": total_ci_low,
        "ci_high": total_ci_high,
        "channels": channel_results,
        "has_posterior": has_posterior,
    }


def _build_feasible_bounds(
    channels: list[str],
    current: dict[str, float],
    total_budget: float,
    bounds_pct: dict[str, tuple[float, float]] | None,
    min_ratio: float,
    max_ratio: float,
) -> tuple[list[tuple[float, float]], bool]:
    """Compute per-channel dollar bounds and gracefully expand/relax if infeasible."""
    lowers = np.zeros(len(channels), dtype=float)
    uppers = np.zeros(len(channels), dtype=float)

    for i, ch in enumerate(channels):
        cur = max(0.0, float(current.get(ch, 0.0)))
        if bounds_pct is not None and ch in bounds_pct:
            lo_r, hi_r = bounds_pct[ch]
        else:
            lo_r, hi_r = min_ratio, max_ratio
        lo_r = max(0.0, float(lo_r))
        hi_r = max(lo_r, float(hi_r))

        if cur > 0.0:
            lowers[i] = cur * lo_r
            uppers[i] = cur * hi_r
        else:
            lowers[i] = 0.0
            uppers[i] = max(0.0, float(total_budget))

    adjusted = False
    target = max(0.0, float(total_budget))

    if target == 0.0:
        if np.any(lowers > 0.0) or np.any(uppers > 0.0):
            adjusted = True
        return [(0.0, 0.0) for _ in channels], adjusted

    sum_lo = float(np.sum(lowers))
    if sum_lo > target:
        scale = target / sum_lo
        lowers = lowers * scale
        uppers = np.maximum(uppers, lowers)
        adjusted = True

    sum_hi = float(np.sum(uppers))
    if sum_hi < target:
        if sum_hi > 0.0:
            scale = (target / sum_hi) * 1.0001
            uppers = uppers * scale
        else:
            uppers = np.full(len(channels), target, dtype=float)
        adjusted = True

    bounds = [(float(lo), float(hi)) for lo, hi in zip(lowers, uppers)]
    return bounds, adjusted


def _initial_feasible_guess(
    channels: list[str],
    current: dict[str, float],
    total_budget: float,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Create a feasible starting point inside bounds summing to total_budget."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    cur = np.array([max(0.0, float(current.get(ch, 0.0))) for ch in channels], dtype=float)
    cur_sum = float(np.sum(cur))

    if cur_sum > 0.0:
        x = cur * (total_budget / cur_sum)
    else:
        x = np.full(len(channels), total_budget / max(1, len(channels)), dtype=float)

    x = np.clip(x, lo, hi)
    # Iteratively redistribute residual within box constraints.
    for _ in range(50):
        diff = total_budget - float(np.sum(x))
        if abs(diff) <= 1e-9:
            break
        if diff > 0:
            room = hi - x
            active = room > 1e-12
        else:
            room = x - lo
            active = room > 1e-12
        if not np.any(active):
            break
        weights = room * active
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-12:
            break
        step = diff * (weights / weight_sum)
        x = np.clip(x + step, lo, hi)

    return x


def optimize_budget(
    summary: dict[str, Any],
    total_budget: float,
    bounds_pct: dict[str, tuple[float, float]] | None = None,
    min_ratio: float = 0.5,
    max_ratio: float = 1.5,
    posterior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Maximize expected weekly incremental media revenue subject to budget and box bounds."""
    channels = _get_channels(summary)
    revenue_scale = float(summary["revenue_scale"])
    current_alloc = _get_current_spend(summary, channels)
    target_budget = max(0.0, float(total_budget))

    params = [_get_channel_params(summary, ch) for ch in channels]
    betas = np.array([p[0] for p in params], dtype=float)
    lams = np.array([p[1] for p in params], dtype=float)
    scales = np.array([p[2] for p in params], dtype=float)

    bounds, bounds_adjusted = _build_feasible_bounds(
        channels=channels,
        current=current_alloc,
        total_budget=target_budget,
        bounds_pct=bounds_pct,
        min_ratio=min_ratio,
        max_ratio=max_ratio,
    )

    if target_budget == 0.0:
        opt_alloc = {ch: 0.0 for ch in channels}
        success = True
        message = "Zero budget allocated across all channels."
    else:
        def neg_revenue(x: np.ndarray) -> float:
            total = 0.0
            for i in range(len(channels)):
                total += float(channel_response(max(0.0, float(x[i])), betas[i], lams[i], scales[i], revenue_scale))
            return -total

        def neg_revenue_jac(x: np.ndarray) -> np.ndarray:
            grad = np.zeros(len(channels), dtype=float)
            for i in range(len(channels)):
                grad[i] = -float(marginal_roas(max(0.0, float(x[i])), betas[i], lams[i], scales[i], revenue_scale))
            return grad

        x0 = _initial_feasible_guess(channels, current_alloc, target_budget, bounds)
        constraints = (
            {
                "type": "eq",
                "fun": lambda x: float(np.sum(x) - target_budget),
                "jac": lambda x: np.ones(len(channels), dtype=float),
            },
        )

        # Scale both decision variables (u = x / target_budget) and objective so
        # SLSQP gradients remain O(1) across any currency scale ($1k to $100M+/wk).
        obj_scale = max(1.0, abs(neg_revenue(x0)))
        u0 = x0 / target_budget
        u_bounds = [(lo / target_budget, hi / target_budget) for lo, hi in bounds]
        u_constraints = (
            {
                "type": "eq",
                "fun": lambda u: float(np.sum(u) - 1.0),
                "jac": lambda u: np.ones(len(channels), dtype=float),
            },
        )
        result = minimize(
            lambda u: neg_revenue(u * target_budget) / obj_scale,
            x0=u0,
            jac=lambda u: (neg_revenue_jac(u * target_budget) * target_budget) / obj_scale,
            method="SLSQP",
            bounds=u_bounds,
            constraints=u_constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )

        x_opt = np.clip(
            result.x * target_budget,
            np.array([b[0] for b in bounds], dtype=float),
            np.array([b[1] for b in bounds], dtype=float),
        )
        opt_sum = float(np.sum(x_opt))
        if opt_sum > 0.0 and abs(opt_sum - target_budget) > 1e-6:
            # Fine projection back onto exact budget sum while respecting bounds.
            x_opt = _initial_feasible_guess(
                channels,
                {ch: float(x_opt[i]) for i, ch in enumerate(channels)},
                target_budget,
                bounds,
            )

        # Guard against rare numerical regression when optimizing current budget inside bounds.
        if abs(sum(current_alloc.values()) - target_budget) <= 1e-6:
            cur_vec = np.array([current_alloc[ch] for ch in channels], dtype=float)
            cur_in_bounds = all(
                bounds[i][0] - 1e-6 <= cur_vec[i] <= bounds[i][1] + 1e-6
                for i in range(len(channels))
            )
            if cur_in_bounds and (-neg_revenue(cur_vec)) > (-neg_revenue(x_opt)):
                x_opt = cur_vec

        opt_alloc = {ch: max(0.0, float(x_opt[i])) for i, ch in enumerate(channels)}
        success = bool(result.success)
        message = str(result.message)
        cur_total_val = sum(current_alloc.values())
        if cur_total_val > 0.0 and target_budget > 10.0 * cur_total_val:
            message = f"{message} (Note: target budget >10x current spend; response curves are near saturation asymptote.)"

    current_sim = simulate_allocation(summary, current_alloc, posterior=posterior)
    optimal_sim = simulate_allocation(summary, opt_alloc, posterior=posterior)

    delta_spend = optimal_sim["total_spend"] - current_sim["total_spend"]
    delta_revenue = optimal_sim["total_revenue"] - current_sim["total_revenue"]
    lift_pct = (
        (delta_revenue / current_sim["total_revenue"]) * 100.0
        if current_sim["total_revenue"] > 0.0
        else 0.0
    )

    lift_ci_low: float | None = None
    lift_ci_high: float | None = None
    cur_draws_map = _posterior_channel_revenues(channels, current_alloc, posterior)
    opt_draws_map = _posterior_channel_revenues(channels, opt_alloc, posterior)
    if cur_draws_map is not None and opt_draws_map is not None:
        cur_tot = sum(cur_draws_map[ch] for ch in channels)
        opt_tot = sum(opt_draws_map[ch] for ch in channels)
        delta_draws = opt_tot - cur_tot
        lift_ci_low = float(np.percentile(delta_draws, 5))
        lift_ci_high = float(np.percentile(delta_draws, 95))

    return {
        "optimal_allocation": opt_alloc,
        "current_allocation": current_alloc,
        "current_sim": current_sim,
        "optimal_sim": optimal_sim,
        "delta_spend": float(delta_spend),
        "delta_revenue": float(delta_revenue),
        "lift_pct": float(lift_pct),
        "lift_ci_low": lift_ci_low,
        "lift_ci_high": lift_ci_high,
        "success": success,
        "message": message,
        "total_budget": float(target_budget),
        "bounds_used": {ch: bounds[i] for i, ch in enumerate(channels)},
        "bounds_adjusted": bounds_adjusted,
    }


def compare_scenarios(
    summary: dict[str, Any],
    current: dict[str, float],
    proposed: dict[str, float],
    posterior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare any two spend allocations with optional posterior uncertainty on the delta."""
    channels = _get_channels(summary)
    current_sim = simulate_allocation(summary, current, posterior=posterior)
    proposed_sim = simulate_allocation(summary, proposed, posterior=posterior)

    delta_spend_by_channel = {
        ch: proposed_sim["channels"][ch]["spend"] - current_sim["channels"][ch]["spend"]
        for ch in channels
    }
    delta_revenue_by_channel = {
        ch: proposed_sim["channels"][ch]["revenue"] - current_sim["channels"][ch]["revenue"]
        for ch in channels
    }

    total_delta_spend = proposed_sim["total_spend"] - current_sim["total_spend"]
    total_delta_revenue = proposed_sim["total_revenue"] - current_sim["total_revenue"]
    lift_pct = (
        (total_delta_revenue / current_sim["total_revenue"]) * 100.0
        if current_sim["total_revenue"] > 0.0
        else 0.0
    )

    ci_low_delta: float | None = None
    ci_high_delta: float | None = None
    cur_draws_map = _posterior_channel_revenues(channels, current, posterior)
    prop_draws_map = _posterior_channel_revenues(channels, proposed, posterior)
    if cur_draws_map is not None and prop_draws_map is not None:
        cur_tot = sum(cur_draws_map[ch] for ch in channels)
        prop_tot = sum(prop_draws_map[ch] for ch in channels)
        delta_draws = prop_tot - cur_tot
        ci_low_delta = float(np.percentile(delta_draws, 5))
        ci_high_delta = float(np.percentile(delta_draws, 95))

    return {
        "current_sim": current_sim,
        "proposed_sim": proposed_sim,
        "delta_spend_by_channel": delta_spend_by_channel,
        "delta_revenue_by_channel": delta_revenue_by_channel,
        "total_delta_spend": float(total_delta_spend),
        "total_delta_revenue": float(total_delta_revenue),
        "lift_pct": float(lift_pct),
        "ci_low_delta": ci_low_delta,
        "ci_high_delta": ci_high_delta,
    }
