"""Executive-grade 4-tab Streamlit dashboard for Causal MMM & AI Strategist."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.optimizer import (  # noqa: E402
    load_posterior,
    load_summary,
    optimize_budget,
    simulate_allocation,
)
from src.strategist import (  # noqa: E402
    QUICK_PROMPTS,
    answer_query,
    is_ollama_available,
)
from src.transforms import (  # noqa: E402
    CHANNELS,
    CHANNEL_LABELS,
    channel_response,
    marginal_roas,
    saturation_level_pct,
)

# ---------------------------------------------------------------------------
# Design Tokens & Constants
# ---------------------------------------------------------------------------
SLATE = "#0F172A"
SLATE_MID = "#334155"
SLATE_MUTED = "#64748B"
BORDER = "#E2E8F0"
BG_SOFT = "#F8FAFC"
EMERALD = "#059669"
INDIGO = "#4F46E5"
AMBER = "#D97706"
CORAL = "#E11D48"
SKY = "#0284C7"

CHANNEL_PALETTE = [INDIGO, EMERALD, AMBER, CORAL, SKY, "#7C3AED"]

ARTIFACTS_DIR = ROOT / "artifacts"
SUMMARY_PATH = ARTIFACTS_DIR / "mmm_summary.json"
WEEKLY_PATH = ARTIFACTS_DIR / "weekly_contributions.csv"
COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
POSTERIOR_PATH = ARTIFACTS_DIR / "posterior_draws.npz"

DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"

# ---------------------------------------------------------------------------
# Page Config & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Causal MMM & Budget Engine — Ihsaan Want",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }}
    h1, h2, h3 {{
        letter-spacing: -0.02em;
    }}
    .exec-hero {{
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        padding: 0 0 1rem 0;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.28);
    }}
    .exec-hero h1 {{
        font-size: 1.5rem;
        margin: 0 0 0.2rem 0;
        font-weight: 600;
        letter-spacing: -0.03em;
    }}
    .exec-hero p {{
        color: #64748B;
        margin: 0;
        font-size: 0.9rem;
        line-height: 1.45;
    }}
    .exec-author {{
        text-align: right;
        white-space: nowrap;
        flex-shrink: 0;
    }}
    .exec-author .author-label {{
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748B;
        font-weight: 500;
    }}
    .exec-author .author-name {{
        font-size: 0.9rem;
        font-weight: 600;
        color: #0F172A;
        margin-top: 0.05rem;
    }}
    .exec-footer {{
        margin-top: 2.25rem;
        padding-top: 0.85rem;
        border-top: 1px solid #E2E8F0;
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #64748B;
    }}
    .kpi-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        height: 100%;
    }}
    .kpi-card.emerald, .kpi-card.amber, .kpi-card.coral, .kpi-card.slate {{
        border-color: #E2E8F0;
    }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.5rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.28rem;
    }}
    .badge {{
        display: inline-block;
        padding: 0.16rem 0.5rem;
        border-radius: 4px;
        font-size: 0.7rem;
        font-weight: 500;
        letter-spacing: 0.02em;
        border: 1px solid rgba(148, 163, 184, 0.32);
        color: #94A3B8;
        background: transparent;
    }}
    .badge-emerald {{ color: {EMERALD}; border-color: rgba(5, 150, 105, 0.35); }}
    .badge-indigo {{ color: {INDIGO}; border-color: rgba(79, 70, 229, 0.35); }}
    .badge-amber {{ color: {AMBER}; border-color: rgba(217, 119, 6, 0.35); }}
    .badge-coral {{ color: {CORAL}; border-color: rgba(225, 29, 72, 0.35); }}
    .section-note {{
        border-left: 2px solid rgba(148, 163, 184, 0.45);
        padding: 0.4rem 0.85rem;
        color: #94A3B8;
        font-size: 0.84rem;
        margin-bottom: 1rem;
    }}
    .stTabs [data-baseweb="tab-list"] {{
        gap: 1.25rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.24);
    }}
    .stTabs [data-baseweb="tab"] {{
        padding: 0.45rem 0;
        font-weight: 500;
        font-size: 0.86rem;
        color: #94A3B8;
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: inherit;
    }}
    .stTabs [aria-selected="true"] {{
        font-weight: 600;
        border-bottom: 2px solid {INDIGO} !important;
        color: {INDIGO} !important;
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Formatting & Chart Helpers
# ---------------------------------------------------------------------------
def fmt_currency(val: float, decimals: int = 0) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}${abs_val / 1_000_000_000:,.2f}B"
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:,.1f}M"
    if abs_val >= 100_000 and decimals == 0:
        return f"{sign}${abs_val / 1_000:,.0f}K"
    return f"{sign}${abs_val:,.{decimals}f}"


def fmt_pct(val: float, decimals: int = 1, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    prefix = "+" if signed and val > 0 else ""
    return f"{prefix}{val:.{decimals}f}%"


def kpi_card(label: str, value: str, sub: str = "", accent: str = "indigo") -> str:
    return (
        f'<div class="kpi-card {accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def apply_exec_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    y_title: str = "",
    x_title: str = "",
    hovermode: str = "x unified",
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A"), x=0, xanchor="left"),
        height=height,
        margin=dict(l=16, r=16, t=48 if title else 24, b=88),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color="#334155"),
        hovermode=hovermode,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#475569"),
        ),
        xaxis=dict(
            title=x_title,
            showgrid=False,
            linecolor="#CBD5E1",
            tickfont=dict(color="#475569", size=11),
        ),
        yaxis=dict(
            title=y_title,
            gridcolor="#F1F5F9",
            zerolinecolor="#CBD5E1",
            tickfont=dict(color="#475569", size=11),
        ),
    )
    return fig


def channel_color(ch: str) -> str:
    idx = CHANNELS.index(ch) if ch in CHANNELS else 0
    return CHANNEL_PALETTE[idx % len(CHANNEL_PALETTE)]


def ch_label(ch: str) -> str:
    return CHANNEL_LABELS.get(ch, ch.replace("_", " ").title())


# ---------------------------------------------------------------------------
# Cached Artifact Loaders (Gracefully Guarded)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def cached_load_summary(path_str: str) -> dict[str, Any]:
    return load_summary(path_str)


@st.cache_data(show_spinner=False)
def cached_load_csv(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    for col in ("date_week", "week", "date", "ds"):
        if col in df.columns:
            try:
                df[col] = pd.to_datetime(df[col])
            except Exception:
                pass
    return df


@st.cache_resource(show_spinner=False)
def cached_load_posterior(path_str: str) -> dict[str, np.ndarray] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return load_posterior(path_str)
    except Exception:
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _get_channel_stats(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = summary.get("channel_params")
    if isinstance(raw, dict):
        return raw
    raw = summary.get("channels", {})
    if isinstance(raw, dict):
        return raw
    return {}


def _extract_channel_params(
    ch: str, ch_info: dict[str, Any], posterior: dict[str, np.ndarray] | None
) -> dict[str, Any]:
    """Extract point estimates for adstock & saturation transforms with fallbacks."""
    alpha = _safe_float(
        ch_info.get("alpha_mean", ch_info.get("adstock_alpha", ch_info.get("alpha", 0.5))), 0.5
    )
    k = _safe_float(
        ch_info.get("lam_mean", ch_info.get("k", ch_info.get("saturation_k", ch_info.get("ec", 1.0)))),
        1.0,
    )
    beta = _safe_float(ch_info.get("beta_mean", ch_info.get("beta", 1.0)), 1.0)
    slope = _safe_float(ch_info.get("slope_mean", ch_info.get("hill_slope", ch_info.get("s", 1.0))), 1.0)
    scale = _safe_float(ch_info.get("spend_scale", ch_info.get("max_spend", ch_info.get("scale", 1.0))), 1.0)

    alpha_draws = None
    if posterior is not None:
        idx = CHANNELS.index(ch) if ch in CHANNELS else None
        for key in (f"alpha_{ch}", f"{ch}_alpha"):
            if key in posterior:
                alpha_draws = np.asarray(posterior[key]).ravel()
                break
        if alpha_draws is None and "alpha" in posterior and idx is not None:
            arr = np.asarray(posterior["alpha"])
            if arr.ndim == 2 and arr.shape[1] > idx:
                alpha_draws = arr[:, idx]

    return {
        "alpha": alpha,
        "alpha_draws": alpha_draws,
        "k": k,
        "beta": beta,
        "slope": slope,
        "scale": scale if scale > 0 else 1.0,
    }


def _eval_curve(
    spend: np.ndarray | float,
    ch: str,
    ch_info: dict[str, Any],
    summary: dict[str, Any],
) -> np.ndarray:
    """Call src.transforms.channel_response safely using available summary params."""
    spend_arr = np.asarray(spend, dtype=float)
    beta = _safe_float(ch_info.get("beta_mean", ch_info.get("beta", 1.0)), 1.0)
    lam = _safe_float(
        ch_info.get("lam_mean", ch_info.get("lam", ch_info.get("saturation_k", ch_info.get("ec", 1.0)))),
        1.0,
    )
    spend_scale = _safe_float(
        ch_info.get("spend_scale", summary.get("spend_scales", {}).get(ch, 1.0)), 1.0
    )
    rev_scale = _safe_float(summary.get("revenue_scale", 1.0), 1.0)

    # Support both (spend, beta, lam, ...) and dict-based signatures cleanly.
    try:
        out = channel_response(spend_arr, beta=beta, lam=lam, spend_scale=spend_scale, revenue_scale=rev_scale)
        return np.asarray(out, dtype=float)
    except TypeError:
        pass
    try:
        out = channel_response(spend_arr, beta=beta, lam=lam)
        return np.asarray(out, dtype=float)
    except TypeError:
        pass
    try:
        out = channel_response(spend_arr, beta, lam)
        return np.asarray(out, dtype=float)
    except Exception:
        # Clean logistic/saturation fallback only for visualization if signature differs.
        norm = np.maximum(spend_arr, 0.0) / max(spend_scale, 1e-9)
        return beta * rev_scale * (1.0 - np.exp(-lam * norm))


def _eval_marginal_roas(
    spend: float,
    ch: str,
    ch_info: dict[str, Any],
    summary: dict[str, Any],
) -> float:
    beta = _safe_float(ch_info.get("beta_mean", ch_info.get("beta", 1.0)), 1.0)
    lam = _safe_float(
        ch_info.get("lam_mean", ch_info.get("lam", ch_info.get("saturation_k", ch_info.get("ec", 1.0)))),
        1.0,
    )
    spend_scale = _safe_float(
        ch_info.get("spend_scale", summary.get("spend_scales", {}).get(ch, 1.0)), 1.0
    )
    rev_scale = _safe_float(summary.get("revenue_scale", 1.0), 1.0)

    try:
        return float(marginal_roas(spend, beta=beta, lam=lam, spend_scale=spend_scale, revenue_scale=rev_scale))
    except TypeError:
        pass
    try:
        return float(marginal_roas(spend, beta=beta, lam=lam))
    except TypeError:
        pass
    try:
        return float(marginal_roas(spend, beta, lam))
    except Exception:
        eps = max(spend * 0.01, 100.0)
        y1 = float(_eval_curve(spend + eps, ch, ch_info, summary))
        y0 = float(_eval_curve(max(spend - eps, 0.0), ch, ch_info, summary))
        return (y1 - y0) / (spend + eps - max(spend - eps, 0.0))


def _eval_saturation_pct(
    spend: float,
    ch: str,
    ch_info: dict[str, Any],
    summary: dict[str, Any],
) -> float:
    lam = _safe_float(
        ch_info.get("lam_mean", ch_info.get("lam", ch_info.get("saturation_k", ch_info.get("ec", 1.0)))),
        1.0,
    )
    spend_scale = _safe_float(
        ch_info.get("spend_scale", summary.get("spend_scales", {}).get(ch, 1.0)), 1.0
    )
    try:
        return float(saturation_level_pct(spend, lam=lam, spend_scale=spend_scale))
    except TypeError:
        pass
    try:
        return float(saturation_level_pct(spend, lam=lam))
    except Exception:
        return _safe_float(ch_info.get("saturation_pct", 0.0))


def _run_optimizer_safe(
    summary: dict[str, Any],
    posterior: dict[str, np.ndarray] | None,
    total_budget: float,
    min_mult: float,
    max_mult: float,
) -> dict[str, Any]:
    """Call src.optimizer.optimize_budget using the exact module signature."""
    return optimize_budget(
        summary=summary,
        total_budget=total_budget,
        min_ratio=min_mult,
        max_ratio=max_mult,
        posterior=posterior,
    )


# ---------------------------------------------------------------------------
# Artifact Availability Guard
# ---------------------------------------------------------------------------
if not SUMMARY_PATH.exists():
    st.markdown(
        """
        <div class="exec-hero">
            <h1>Causal MMM & AI Strategist</h1>
            <p>Executive marketing attribution, saturation analysis, budget optimization, and zero-API scenario planning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "**Model artifacts not found.** Please run the offline Bayesian MMM training pipeline first "
        "to generate `artifacts/mmm_summary.json`, `artifacts/weekly_contributions.csv`, "
        "`artifacts/model_comparison.csv`, and `artifacts/posterior_draws.npz`."
    )
    st.code("conda activate pyenv\npython -m src.train_mmm", language="bash")
    st.stop()

try:
    summary = cached_load_summary(str(SUMMARY_PATH))
except Exception as exc:
    st.error(f"Unable to load `artifacts/mmm_summary.json`: {exc}")
    st.code("python -m src.train_mmm", language="bash")
    st.stop()

weekly_df = cached_load_csv(str(WEEKLY_PATH))
comparison_df = cached_load_csv(str(COMPARISON_PATH))
posterior = cached_load_posterior(str(POSTERIOR_PATH))
ch_stats = _get_channel_stats(summary)
active_channels = [c for c in CHANNELS if c in ch_stats] or list(ch_stats.keys()) or list(CHANNELS)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Causal MMM & Budget Engine")
    st.markdown(
        '<span class="badge badge-emerald">Local Execution &middot; No API Keys</span>',
        unsafe_allow_html=True,
    )
    st.caption("Built by **Ihsaan Want** &middot; MIT License")
    st.markdown("")

    n_weeks = summary.get("n_weeks", len(weekly_df) if weekly_df is not None else "—")
    train_weeks = summary.get("train_weeks", "—")
    test_weeks = summary.get("test_weeks", 26)
    date_range = summary.get("date_range")
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        date_start, date_end = date_range[0], date_range[1]
    else:
        date_start = summary.get("date_start", "—")
        date_end = summary.get("date_end", "—")

    st.markdown("**Dataset Snapshot**")
    st.caption(
        f"Observations: **{n_weeks} weeks**\n\n"
        f"Date Range: **{date_start}** to **{date_end}**\n\n"
        f"Split: **{train_weeks}** train / **{test_weeks}** holdout weeks"
    )

    st.divider()
    st.markdown("**AI Strategist Backend**")
    ollama_ready = False
    try:
        ollama_ready = bool(is_ollama_available())
    except Exception:
        ollama_ready = False

    backend_choice = st.radio(
        "Choose strategist engine",
        options=[
            "Deterministic Engine (Cloud-Ready)",
            f"Local Ollama ({DEFAULT_OLLAMA_MODEL})",
        ],
        index=0,
        label_visibility="collapsed",
    )
    selected_backend = "ollama" if "Ollama" in backend_choice else "deterministic"

    if ollama_ready:
        st.markdown(
            f'<span class="badge badge-emerald">Ollama Online &middot; {DEFAULT_OLLAMA_MODEL}</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="badge badge-amber">Ollama Offline &middot; Fallback Ready</span>',
            unsafe_allow_html=True,
        )
        if selected_backend == "ollama":
            st.caption("Local Ollama server not detected; queries will fall back gracefully to the deterministic engine.")

    st.divider()
    with st.expander("Honest Model Limitations"):
        st.markdown(
            """
            - **Observational Inference:** Aggregate weekly MMM estimates conditional associations, not randomized geo-holdout causation.
            - **Extrapolation Risk:** Saturation curves lose reliability far outside historical spend ranges. Guardrails default to 50%–150%.
            - **Omitted Variables:** Unobserved shocks (competitor promos, stockouts, creative fatigue) can bias channel credit.
            - **Prior Sensitivity:** Weakly informative priors regularize collinear channels; triangulate with lift experiments.
            """
        )

    if posterior is None:
        st.caption("Note: `posterior_draws.npz` not found; credible ribbons are disabled.")
    if weekly_df is None:
        st.caption("Note: `weekly_contributions.csv` not found; weekly time-series chart is disabled.")

# ---------------------------------------------------------------------------
# Hero Header & Tabs
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="exec-hero">
        <div>
            <h1>Causal MMM &amp; Budget Optimization Engine</h1>
            <p>Bayesian attribution, adstock &amp; saturation diagnostics, constrained SLSQP budget optimization, and local scenario simulation on 209 weeks of real retail data.</p>
        </div>
        <div class="exec-author">
            <div class="author-label">Author</div>
            <div class="author-name">Ihsaan Want</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Executive Overview",
        "Adstock & Saturation",
        "Budget Optimizer",
        "Scenario Simulator",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Executive Overview & Attribution
# ---------------------------------------------------------------------------
with tab1:
    total_revenue = _safe_float(summary.get("total_revenue", 0.0))
    if total_revenue == 0.0 and weekly_df is not None and "actual_revenue" in weekly_df.columns:
        total_revenue = float(weekly_df["actual_revenue"].sum())

    base_revenue = _safe_float(summary.get("base_revenue", summary.get("total_base_revenue", 0.0)))
    media_revenue = _safe_float(
        summary.get(
            "media_revenue",
            summary.get(
                "total_media_revenue",
                sum(_safe_float(ch_stats.get(c, {}).get("total_contribution", ch_stats.get(c, {}).get("contribution", 0.0))) for c in active_channels),
            ),
        )
    )
    total_spend = _safe_float(
        summary.get(
            "total_spend",
            sum(_safe_float(ch_stats.get(c, {}).get("total_spend", 0.0)) for c in active_channels),
        )
    )
    media_lift_pct = (media_revenue / total_revenue * 100.0) if total_revenue > 0 else _safe_float(summary.get("media_share_pct", 0.0))
    overall_roas = (media_revenue / total_spend) if total_spend > 0 else _safe_float(summary.get("overall_roas", 0.0))

    # Extract holdout error vs. Ridge baseline from summary validation or model_comparison.csv
    val = summary.get("validation", {}) if isinstance(summary.get("validation"), dict) else {}
    mmm_rmse = val.get("mmm_test_rmse")
    ridge_rmse = val.get("baseline_test_rmse")
    if comparison_df is not None and not comparison_df.empty:
        model_col = next((c for c in ("model", "Model", "name") if c in comparison_df.columns), None)
        rmse_col = next((c for c in ("test_rmse", "holdout_rmse", "rmse", "RMSE") if c in comparison_df.columns), None)
        if model_col and rmse_col:
            for _, row in comparison_df.iterrows():
                mname = str(row[model_col]).lower()
                if "ridge" in mname:
                    ridge_rmse = _safe_float(row[rmse_col], None)
                elif "bayesian" in mname or "mmm" in mname or "pymc" in mname:
                    mmm_rmse = _safe_float(row[rmse_col], mmm_rmse)

    if mmm_rmse is not None and ridge_rmse is not None and ridge_rmse > 0:
        err_delta_pct = (mmm_rmse - ridge_rmse) / ridge_rmse * 100.0
        kpi4_val = fmt_currency(mmm_rmse)
        kpi4_sub = f"{fmt_pct(err_delta_pct, signed=True)} vs. Ridge ({fmt_currency(ridge_rmse)})"
    elif mmm_rmse is not None:
        kpi4_val = fmt_currency(mmm_rmse)
        kpi4_sub = "26-week holdout RMSE"
    else:
        kpi4_val = "—"
        kpi4_sub = "Run training for holdout metrics"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Total Revenue", fmt_currency(total_revenue), f"Across {n_weeks} weeks", "slate"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Media-Driven Lift", fmt_pct(media_lift_pct), f"{fmt_currency(media_revenue)} incremental", "emerald"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Overall Avg ROAS", f"{overall_roas:.2f}×", f"On {fmt_currency(total_spend)} spend", "indigo"), unsafe_allow_html=True)
    c4.markdown(kpi_card("Holdout RMSE", kpi4_val, kpi4_sub, "amber"), unsafe_allow_html=True)

    st.markdown("")
    col_wf, col_ts = st.columns([5, 7], gap="medium")

    with col_wf:
        wf_labels = ["Base Demand"] + [ch_label(c) for c in active_channels] + ["Total Revenue"]
        wf_contribs = [
            _safe_float(ch_stats.get(c, {}).get("total_contribution", ch_stats.get(c, {}).get("contribution", 0.0)))
            for c in active_channels
        ]
        inferred_base = base_revenue if base_revenue > 0 else max(total_revenue - sum(wf_contribs), 0.0)
        wf_values = [inferred_base] + wf_contribs + [inferred_base + sum(wf_contribs)]
        wf_measures = ["absolute"] + ["relative"] * len(active_channels) + ["total"]

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=wf_measures,
                x=wf_labels,
                y=wf_values,
                text=[fmt_currency(v) for v in wf_values],
                textposition="outside",
                textfont=dict(size=10, color="#334155"),
                connector=dict(line=dict(color="#CBD5E1", width=1.1)),
                increasing=dict(marker=dict(color=EMERALD)),
                decreasing=dict(marker=dict(color=CORAL)),
                totals=dict(marker=dict(color="#0F172A")),
            )
        )
        apply_exec_layout(
            fig_wf,
            title="Revenue Attribution Waterfall",
            height=440,
            y_title="Revenue ($)",
            hovermode="closest",
        )
        fig_wf.update_layout(showlegend=False, margin=dict(l=16, r=16, t=48, b=96))
        fig_wf.update_xaxes(tickangle=-32)
        fig_wf.update_yaxes(tickprefix="$", rangemode="tozero")
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_ts:
        if weekly_df is not None and not weekly_df.empty:
            date_col = next((c for c in ("date_week", "date", "week", "ds") if c in weekly_df.columns), None)
            x_vals = weekly_df[date_col] if date_col else weekly_df.index

            fig_ts = go.Figure()
            base_col = next((c for c in ("base", "base_demand", "baseline", "intercept") if c in weekly_df.columns), None)
            if base_col:
                fig_ts.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=weekly_df[base_col],
                        name="Base Demand",
                        stackgroup="one",
                        mode="lines",
                        line=dict(width=0.6, color="#94A3B8"),
                        fillcolor="rgba(148, 163, 184, 0.35)",
                    )
                )

            for ch in active_channels:
                cand_cols = [f"{ch}_contribution", f"{ch}_contrib", ch]
                col_match = next((c for c in cand_cols if c in weekly_df.columns), None)
                if col_match:
                    fig_ts.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=weekly_df[col_match],
                            name=ch_label(ch),
                            stackgroup="one",
                            mode="lines",
                            line=dict(width=0.6, color=channel_color(ch)),
                        )
                    )

            pred_col = next((c for c in ("predicted_revenue", "predicted", "y_hat", "pred") if c in weekly_df.columns), None)
            if pred_col:
                fig_ts.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=weekly_df[pred_col],
                        name="Predicted",
                        mode="lines",
                        line=dict(color=INDIGO, width=1.8, dash="dot"),
                    )
                )

            actual_col = next((c for c in ("actual_revenue", "revenue", "actual", "y") if c in weekly_df.columns), None)
            if actual_col:
                fig_ts.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=weekly_df[actual_col],
                        name="Actual Revenue",
                        mode="lines",
                        line=dict(color="#0F172A", width=1.9),
                    )
                )

            # Subtle holdout shading for final test weeks
            holdout_n = int(_safe_float(summary.get("test_weeks", 26), 26))
            if len(weekly_df) > holdout_n:
                split_x = x_vals.iloc[-holdout_n] if hasattr(x_vals, "iloc") else x_vals[-holdout_n]
                end_x = x_vals.iloc[-1] if hasattr(x_vals, "iloc") else x_vals[-1]
                fig_ts.add_vrect(
                    x0=split_x,
                    x1=end_x,
                    fillcolor="rgba(79, 70, 229, 0.08)",
                    line_width=1,
                    line_dash="dash",
                    line_color=INDIGO,
                    annotation_text=f"{holdout_n}w Holdout",
                    annotation_position="top left",
                    annotation_font=dict(size=10, color=INDIGO),
                )

            apply_exec_layout(
                fig_ts,
                title="Weekly Revenue: Actual vs. Predicted",
                height=440,
                y_title="Revenue ($)",
            )
            fig_ts.update_yaxes(tickprefix="$")
            st.plotly_chart(fig_ts, use_container_width=True)
        else:
            st.info("Weekly contribution breakdown (`artifacts/weekly_contributions.csv`) is not available.")

    # Channel ROI Table
    st.markdown("#### Channel Performance & Uncertainty")
    rows = []
    for ch in active_channels:
        info = ch_stats.get(ch, {})
        spend_tot = _safe_float(info.get("total_spend", 0.0))
        contrib = _safe_float(info.get("total_contribution", info.get("contribution", 0.0)))
        ci_low = info.get("avg_roas_hdi_low", info.get("roas_ci_low"))
        ci_high = info.get("avg_roas_hdi_high", info.get("roas_ci_high"))
        avg_roas = _safe_float(info.get("avg_roas", info.get("roas", contrib / spend_tot if spend_tot > 0 else 0.0)))
        m_roas = _safe_float(info.get("marginal_roas", info.get("mroas", 0.0)))
        sat_pct = _safe_float(info.get("saturation_pct", 0.0))
        share_pct = (contrib / media_revenue * 100.0) if media_revenue > 0 else _safe_float(info.get("contribution_share", 0.0)) * 100.0

        if ci_low is not None and ci_high is not None:
            ci_str = f"{_safe_float(ci_low):.2f}× – {_safe_float(ci_high):.2f}×"
        else:
            ci_str = "—"

        rows.append(
            {
                "Channel": ch_label(ch),
                "Total Spend": fmt_currency(spend_tot),
                "Incremental Revenue": fmt_currency(contrib),
                "90% Credible Interval": ci_str,
                "Avg ROAS": f"{avg_roas:.2f}×",
                "Marginal ROAS": f"{m_roas:.2f}×",
                "Saturation": fmt_pct(sat_pct),
                "Share of Media Lift": fmt_pct(share_pct),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Diagnostics & Ground-Truth Recovery Expander
    with st.expander("Model Diagnostics & Ground-Truth Recovery"):
        diag = summary.get("diagnostics", {}) if isinstance(summary.get("diagnostics"), dict) else {}
        d1, d2, d3 = st.columns(3)
        rhat_val = diag.get("r_hat_max", diag.get("max_rhat", summary.get("max_rhat")))
        ess_val = diag.get("ess_min", diag.get("min_ess", summary.get("min_ess")))
        d1.metric("Max R-hat", f"{_safe_float(rhat_val):.3f}" if rhat_val is not None else "—")
        d2.metric("Min Bulk ESS", f"{_safe_float(ess_val):.0f}" if ess_val is not None else "—")
        d3.metric("Divergences", str(diag.get("divergences", summary.get("divergences", "—"))))

        if comparison_df is not None and not comparison_df.empty:
            st.markdown("**Ridge Baseline vs. Bayesian MMM Comparison**")
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        else:
            st.caption("`artifacts/model_comparison.csv` not found.")

        gt = summary.get("ground_truth_recovery")
        if isinstance(gt, dict) and gt:
            st.markdown("**Ground-Truth Recovery Check**")
            st.dataframe(pd.DataFrame(gt).T if all(isinstance(v, dict) for v in gt.values()) else pd.DataFrame([gt]), use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 2: Adstock & Saturation Explorer
# ---------------------------------------------------------------------------
with tab2:
    st.markdown(
        '<div class="section-note">'
        '<strong>Why the margin matters:</strong> Average ROAS summarizes past performance. '
        '<strong>Marginal ROAS</strong> (the slope of the saturation curve at today\'s spend) '
        'determines where the <em>next</em> dollar belongs.'
        "</div>",
        unsafe_allow_html=True,
    )

    selected_ch = st.selectbox(
        "Select marketing channel to inspect",
        options=active_channels,
        format_func=ch_label,
    )
    info = ch_stats.get(selected_ch, {})
    params = _extract_channel_params(selected_ch, info, posterior)
    alpha_val = params["alpha"]
    lags = np.arange(0, 8)
    decay_mean = alpha_val ** lags

    col_ad, col_sat = st.columns(2, gap="medium")

    with col_ad:
        fig_ad = go.Figure()
        if params["alpha_draws"] is not None and len(params["alpha_draws"]) > 0:
            draws = np.clip(params["alpha_draws"], 0.0, 0.999)
            mat = draws[:, None] ** lags[None, :]
            low = np.percentile(mat, 5, axis=0)
            high = np.percentile(mat, 95, axis=0)
            mean_curve = np.mean(mat, axis=0)
            fig_ad.add_trace(
                go.Scatter(
                    x=np.concatenate([lags, lags[::-1]]),
                    y=np.concatenate([high, low[::-1]]),
                    fill="toself",
                    fillcolor="rgba(79, 70, 229, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="90% HDI",
                    hoverinfo="skip",
                )
            )
        else:
            mean_curve = decay_mean

        fig_ad.add_trace(
            go.Scatter(
                x=lags,
                y=mean_curve,
                mode="lines+markers",
                name=f"Decay (α = {alpha_val:.2f})",
                line=dict(color=channel_color(selected_ch), width=2.6),
                marker=dict(size=7),
            )
        )
        apply_exec_layout(
            fig_ad,
            title=f"{ch_label(selected_ch)} — Geometric Adstock Decay",
            height=360,
            x_title="Weeks Since Spend (Lag)",
            y_title="Carryover Weight",
        )
        fig_ad.update_yaxes(range=[0, 1.05])
        st.plotly_chart(fig_ad, use_container_width=True)

    with col_sat:
        cw_map = summary.get("current_weekly_spend", {}) if isinstance(summary.get("current_weekly_spend"), dict) else {}
        avg_weekly_spend = _safe_float(
            cw_map.get(
                selected_ch,
                info.get("avg_weekly_spend", info.get("mean_weekly_spend", info.get("total_spend", 0.0) / max(_safe_float(n_weeks, 1.0), 1.0))),
            )
        )
        max_plot_spend = max(avg_weekly_spend * 2.2, _safe_float(info.get("max_weekly_spend", 0.0)) * 1.25, 10_000.0)
        spend_grid = np.linspace(0, max_plot_spend, 120)
        resp_grid = _eval_curve(spend_grid, selected_ch, info, summary)
        curr_resp = float(_eval_curve(avg_weekly_spend, selected_ch, info, summary))
        curr_mroas = _eval_marginal_roas(avg_weekly_spend, selected_ch, info, summary)
        curr_sat = _eval_saturation_pct(avg_weekly_spend, selected_ch, info, summary)

        fig_sat = go.Figure()
        fig_sat.add_trace(
            go.Scatter(
                x=spend_grid,
                y=resp_grid,
                mode="lines",
                name="Response Curve",
                line=dict(color=channel_color(selected_ch), width=2.6),
            )
        )

        # Tangent line around current weekly spend illustrating Marginal ROAS
        span = max_plot_spend * 0.18
        tx = np.array([max(avg_weekly_spend - span, 0.0), min(avg_weekly_spend + span, max_plot_spend)])
        ty = curr_resp + curr_mroas * (tx - avg_weekly_spend)
        fig_sat.add_trace(
            go.Scatter(
                x=tx,
                y=ty,
                mode="lines",
                name=f"Slope (mROAS {curr_mroas:.2f}×)",
                line=dict(color=AMBER, width=2.0, dash="dash"),
            )
        )
        fig_sat.add_trace(
            go.Scatter(
                x=[avg_weekly_spend],
                y=[curr_resp],
                mode="markers",
                name="Current Avg Spend",
                marker=dict(size=11, color="#0F172A", line=dict(color="#FFFFFF", width=2)),
            )
        )
        fig_sat.add_annotation(
            x=avg_weekly_spend,
            y=curr_resp,
            text=f"mROAS: {curr_mroas:.2f}×<br>Sat: {curr_sat:.0f}%",
            showarrow=True,
            arrowhead=2,
            ax=36,
            ay=-40,
            bgcolor="#FFFFFF",
            bordercolor="#CBD5E1",
            borderwidth=1,
            font=dict(size=11, color="#0F172A"),
        )

        apply_exec_layout(
            fig_sat,
            title=f"{ch_label(selected_ch)} — Saturation Curve",
            height=360,
            x_title="Weekly Spend ($)",
            y_title="Incremental Revenue ($)",
        )
        fig_sat.update_xaxes(tickprefix="$")
        fig_sat.update_yaxes(tickprefix="$")
        st.plotly_chart(fig_sat, use_container_width=True)

    # Cross-channel Average vs. Marginal ROAS comparison
    st.markdown("#### Cross-Channel Efficiency: Average ROAS vs. Marginal ROAS")
    labels = [ch_label(c) for c in active_channels]
    avg_roas_vals = [
        _safe_float(ch_stats.get(c, {}).get("avg_roas", ch_stats.get(c, {}).get("roas", 0.0)))
        for c in active_channels
    ]
    mroas_vals = [
        _safe_float(ch_stats.get(c, {}).get("marginal_roas", ch_stats.get(c, {}).get("mroas", 0.0)))
        for c in active_channels
    ]

    fig_cmp = go.Figure()
    fig_cmp.add_trace(
        go.Bar(
            x=labels,
            y=avg_roas_vals,
            name="Average ROAS",
            marker_color=INDIGO,
            text=[f"{v:.2f}×" for v in avg_roas_vals],
            textposition="outside",
        )
    )
    fig_cmp.add_trace(
        go.Bar(
            x=labels,
            y=mroas_vals,
            name="Marginal ROAS (Next $1)",
            marker_color=EMERALD,
            text=[f"{v:.2f}×" for v in mroas_vals],
            textposition="outside",
        )
    )
    apply_exec_layout(
        fig_cmp,
        title="Average vs. Marginal Return by Channel",
        height=350,
        y_title="Return on Ad Spend (×)",
        hovermode="x",
    )
    fig_cmp.update_layout(barmode="group")
    st.plotly_chart(fig_cmp, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 3: Budget Optimizer
# ---------------------------------------------------------------------------
with tab3:
    cw_map_opt = summary.get("current_weekly_spend", {}) if isinstance(summary.get("current_weekly_spend"), dict) else {}
    current_weekly_spend = {
        c: _safe_float(
            cw_map_opt.get(
                c,
                ch_stats.get(c, {}).get(
                    "avg_weekly_spend",
                    ch_stats.get(c, {}).get("mean_weekly_spend", ch_stats.get(c, {}).get("total_spend", 0.0) / max(_safe_float(n_weeks, 1.0), 1.0)),
                ),
            )
        )
        for c in active_channels
    }
    base_weekly_budget = sum(current_weekly_spend.values()) or 100_000.0

    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 1.0, 1.0], gap="medium")
    with ctrl1:
        budget_pct = st.slider(
            "Total Weekly Budget (% of current spend)",
            min_value=60,
            max_value=150,
            value=100,
            step=1,
            format="%d%%",
        )
        target_budget = base_weekly_budget * (budget_pct / 100.0)
        target_str = fmt_currency(target_budget).replace("$", r"\$")
        base_str = fmt_currency(base_weekly_budget).replace("$", r"\$")
        st.caption(f"Target weekly budget: **{target_str}** (current: {base_str})")

    with ctrl2:
        min_shift_pct = st.slider(
            "Channel Floor (% of current)",
            min_value=0,
            max_value=100,
            value=50,
            step=5,
            format="%d%%",
        )
    with ctrl3:
        max_shift_pct = st.slider(
            "Channel Ceiling (% of current)",
            min_value=100,
            max_value=250,
            value=150,
            step=5,
            format="%d%%",
        )

    opt_error = None
    opt_res: dict[str, Any] | None = None
    try:
        opt_res = _run_optimizer_safe(
            summary=summary,
            posterior=posterior,
            total_budget=target_budget,
            min_mult=min_shift_pct / 100.0,
            max_mult=max_shift_pct / 100.0,
        )
    except Exception as exc:
        opt_error = str(exc)

    if opt_error:
        st.error(f"Optimization could not complete with the current guardrails: {opt_error}")
    elif opt_res is not None:
        curr_sim = opt_res.get("current_sim", {}) if isinstance(opt_res.get("current_sim"), dict) else {}
        opt_sim = opt_res.get("optimal_sim", {}) if isinstance(opt_res.get("optimal_sim"), dict) else {}
        curr_lift = _safe_float(curr_sim.get("total_revenue", opt_res.get("current_revenue", 0.0)))
        opt_lift = _safe_float(opt_sim.get("total_revenue", opt_res.get("optimal_revenue", 0.0)))
        delta_rev = _safe_float(opt_res.get("delta_revenue", opt_lift - curr_lift))
        delta_pct = _safe_float(
            opt_res.get("lift_pct", (delta_rev / curr_lift * 100.0) if curr_lift > 0 else 0.0)
        )
        ci_lo = opt_res.get("lift_ci_low")
        ci_hi = opt_res.get("lift_ci_high")
        ci_note = (
            f"90% CI: {fmt_currency(_safe_float(ci_lo))} to {fmt_currency(_safe_float(ci_hi))}"
            if ci_lo is not None and ci_hi is not None
            else "Point estimate (posterior CI unavailable)"
        )

        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi_card("Current Weekly Media Lift", fmt_currency(curr_lift), f"Budget: {fmt_currency(base_weekly_budget)}/wk", "slate"), unsafe_allow_html=True)
        k2.markdown(kpi_card("Optimal Weekly Media Lift", fmt_currency(opt_lift), f"Budget: {fmt_currency(target_budget)}/wk", "indigo"), unsafe_allow_html=True)
        k3.markdown(
            kpi_card(
                "Projected Lift Gain",
                f"{fmt_currency(delta_rev)} ({fmt_pct(delta_pct, signed=True)})",
                ci_note,
                "emerald" if delta_rev >= 0 else "coral",
            ),
            unsafe_allow_html=True,
        )

        opt_spend_map = opt_res.get("optimal_allocation", opt_res.get("optimal_spend", {}))
        curr_spend_map = opt_res.get("current_allocation", current_weekly_spend)
        ch_order = list(opt_spend_map.keys()) if opt_spend_map else active_channels

        labels_opt = [ch_label(c) for c in ch_order]
        curr_vals = [_safe_float(curr_spend_map.get(c, current_weekly_spend.get(c, 0.0))) for c in ch_order]
        opt_vals = [_safe_float(opt_spend_map.get(c, curr_vals[i])) for i, c in enumerate(ch_order)]
        shift_vals = [o - c for c, o in zip(curr_vals, opt_vals)]

        st.markdown("")
        col_g1, col_g2 = st.columns(2, gap="medium")

        with col_g1:
            fig_alloc = go.Figure()
            fig_alloc.add_trace(
                go.Bar(x=labels_opt, y=curr_vals, name="Current Spend", marker_color="#94A3B8")
            )
            fig_alloc.add_trace(
                go.Bar(x=labels_opt, y=opt_vals, name="Optimal Spend", marker_color=INDIGO)
            )
            apply_exec_layout(
                fig_alloc,
                title="Current vs. Optimal Weekly Spend",
                height=360,
                y_title="Weekly Spend ($)",
                hovermode="x",
            )
            fig_alloc.update_layout(barmode="group")
            fig_alloc.update_yaxes(tickprefix="$")
            st.plotly_chart(fig_alloc, use_container_width=True)

        with col_g2:
            colors_shift = [EMERALD if v >= 0 else CORAL for v in shift_vals]
            fig_shift = go.Figure(
                go.Bar(
                    x=labels_opt,
                    y=shift_vals,
                    marker_color=colors_shift,
                    text=[fmt_currency(v) for v in shift_vals],
                    textposition="outside",
                    name="Dollar Shift",
                )
            )
            apply_exec_layout(
                fig_shift,
                title="Recommended Reallocation Shift ($/week)",
                height=360,
                y_title="Change vs. Current ($)",
                hovermode="closest",
            )
            fig_shift.update_layout(showlegend=False)
            fig_shift.update_yaxes(tickprefix="$", zeroline=True, zerolinecolor="rgba(148,163,184,0.45)", zerolinewidth=1.2)
            st.plotly_chart(fig_shift, use_container_width=True)

        alloc_rows = []
        for c, label, cv, ov, sv in zip(ch_order, labels_opt, curr_vals, opt_vals, shift_vals):
            pct_chg = ((ov - cv) / cv * 100.0) if cv > 0 else 0.0
            alloc_rows.append(
                {
                    "Channel": label,
                    "Current Weekly Spend ($)": round(cv, 2),
                    "Optimal Weekly Spend ($)": round(ov, 2),
                    "Shift ($/wk)": round(sv, 2),
                    "Shift (%)": round(pct_chg, 1),
                    "Current Share (%)": round((cv / sum(curr_vals) * 100.0) if sum(curr_vals) > 0 else 0.0, 1),
                    "Optimal Share (%)": round((ov / sum(opt_vals) * 100.0) if sum(opt_vals) > 0 else 0.0, 1),
                }
            )
        alloc_df = pd.DataFrame(alloc_rows)
        st.dataframe(
            alloc_df.style.format(
                {
                    "Current Weekly Spend ($)": "${:,.0f}",
                    "Optimal Weekly Spend ($)": "${:,.0f}",
                    "Shift ($/wk)": "${:+,.0f}",
                    "Shift (%)": "{:+.1f}%",
                    "Current Share (%)": "{:.1f}%",
                    "Optimal Share (%)": "{:.1f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            label="Download Optimal Allocation (CSV)",
            data=alloc_df.to_csv(index=False).encode("utf-8"),
            file_name="optimal_budget_allocation.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# TAB 4: What-If AI Strategist
# ---------------------------------------------------------------------------
with tab4:
    st.markdown(
        '<div class="section-note">'
        'Every numeric claim in the strategist memo is computed deterministically over posterior draws. '
        'Language models never perform raw arithmetic.'
        "</div>",
        unsafe_allow_html=True,
    )

    if "strategist_history" not in st.session_state:
        st.session_state["strategist_history"] = []

    # Quick-prompt chips
    st.caption("Quick executive prompts:")
    chip_cols = st.columns(min(len(QUICK_PROMPTS), 4)) if QUICK_PROMPTS else []
    queued_prompt = None
    for idx, prompt_text in enumerate(QUICK_PROMPTS[:4]):
        with chip_cols[idx]:
            if st.button(prompt_text, key=f"qp_{idx}", use_container_width=True):
                queued_prompt = prompt_text

    user_input = st.chat_input("Ask a what-if question (e.g., 'What if we cut Display by 30% and move it to Search?')")
    active_query = queued_prompt or user_input

    if active_query:
        with st.spinner("Running simulation and drafting executive brief..."):
            try:
                result = answer_query(
                    query=active_query,
                    summary=summary,
                    posterior=posterior,
                    backend=selected_backend,
                    ollama_model=DEFAULT_OLLAMA_MODEL,
                )
            except Exception as exc:
                result = {
                    "intent": "error",
                    "query": active_query,
                    "backend_used": "deterministic",
                    "memo_markdown": f"Unable to complete scenario analysis: `{exc}`",
                    "simulation": None,
                    "assumptions": [],
                    "recommendations": [],
                }
        st.session_state["strategist_history"].append(result)

    def _render_simulation_chart(sim: dict[str, Any], key_suffix: str) -> None:
        curr_map = sim.get("current_allocation") or sim.get("current_spend")
        prop_map = sim.get("optimal_allocation") or sim.get("proposed_spend") or sim.get("new_spend")
        if not curr_map and isinstance(sim.get("current_sim"), dict):
            curr_map = {
                ch: v.get("spend", 0.0)
                for ch, v in sim["current_sim"].get("channels", {}).items()
            }
        if not prop_map and isinstance(sim.get("proposed_sim"), dict):
            prop_map = {
                ch: v.get("spend", 0.0)
                for ch, v in sim["proposed_sim"].get("channels", {}).items()
            }
        if isinstance(curr_map, dict) and isinstance(prop_map, dict) and curr_map:
            chs = list(prop_map.keys())
            labels_s = [ch_label(c) for c in chs]
            cv = [_safe_float(curr_map.get(c, 0.0)) for c in chs]
            pv = [_safe_float(prop_map.get(c, 0.0)) for c in chs]

            fig_sim = go.Figure()
            fig_sim.add_trace(go.Bar(x=labels_s, y=cv, name="Current Spend", marker_color="#94A3B8"))
            fig_sim.add_trace(go.Bar(x=labels_s, y=pv, name="Proposed Spend", marker_color=INDIGO))
            apply_exec_layout(
                fig_sim,
                title="Scenario Spend Comparison ($/week)",
                height=300,
                y_title="Weekly Spend ($)",
                hovermode="x",
            )
            fig_sim.update_layout(barmode="group")
            fig_sim.update_yaxes(tickprefix="$")
            st.plotly_chart(fig_sim, use_container_width=True, key=f"sim_chart_{key_suffix}")

        delta_val = sim.get("total_delta_revenue", sim.get("delta_revenue", sim.get("lift_delta")))
        delta_pct = sim.get("lift_pct", sim.get("lift_delta_pct"))
        if delta_val is not None:
            mc1, mc2 = st.columns(2)
            mc1.metric("Weekly Revenue Delta", fmt_currency(_safe_float(delta_val)))
            if delta_pct is not None:
                mc2.metric("Relative Lift Change", fmt_pct(_safe_float(delta_pct), signed=True))

    history = st.session_state["strategist_history"]
    if not history:
        st.info("Select a quick prompt above or type a budget reallocation question to generate a board-ready brief.")
    else:
        for i, item in enumerate(history):
            with st.chat_message("user"):
                st.write(item.get("query", ""))
            with st.chat_message("assistant"):
                backend_used = item.get("backend_used", "deterministic")
                badge_cls = "badge-emerald" if backend_used == "ollama" else "badge-indigo"
                st.markdown(
                    f'<span class="badge {badge_cls}">Backend: {backend_used}</span> '
                    f'<span class="badge badge-amber">Intent: {item.get("intent", "analysis")}</span>',
                    unsafe_allow_html=True,
                )
                memo_md = item.get("memo_markdown", "")
                st.markdown(memo_md.replace("$", r"\$"))

                sim = item.get("simulation")
                if isinstance(sim, dict) and sim:
                    _render_simulation_chart(sim, key_suffix=str(i))

                recs = item.get("recommendations") or []
                assumptions = item.get("assumptions") or []
                if recs or assumptions:
                    with st.expander("Assumptions, Risks & Recommendations"):
                        if recs:
                            st.markdown("**Key Recommendations**")
                            for r in recs:
                                st.markdown(f"- {r.replace('$', chr(92) + '$')}")
                        if assumptions:
                            st.markdown("**Model Assumptions & Risks**")
                            for a in assumptions:
                                st.markdown(f"- {a.replace('$', chr(92) + '$')}")

                st.download_button(
                    label="Download Executive Brief (.md)",
                    data=memo_md.encode("utf-8"),
                    file_name=f"mmm_executive_brief_{i + 1}.md",
                    mime="text/markdown",
                    key=f"dl_brief_{i}",
                )

        if st.button("Clear Conversation", type="secondary"):
            st.session_state["strategist_history"] = []
            st.rerun()

st.markdown(
    """
    <div class="exec-footer">
        <span>Causal MMM &amp; Budget Optimization Engine &middot; Public US Retail Dataset (sibylhe/mmm_stan, 209 weeks)</span>
        <span>Built by <strong>Ihsaan Want</strong> &middot; MIT License</span>
    </div>
    """,
    unsafe_allow_html=True,
)
