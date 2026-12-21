"""Production Bayesian Marketing Mix Model (PyMC) trained on real weekly retail data.

Dataset: Public anonymized US multi-channel retail MMM dataset (sibylhe/mmm_stan),
209 weekly observations from 2014-08-03 to 2018-07-29 ($22.58B cumulative sales,
$490.9M paid media spend across 10 channels). We model the 8 core high-materiality
paid channels (99.05% of total spend) alongside real US macroeconomic indices
(University of Michigan Consumer Sentiment, EIA Retail Gas Price), store count,
markdown depth, Fourier seasonality, and 13 US retail holiday indicators.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from sklearn.metrics import r2_score, root_mean_squared_error

from src.baseline import (
    FISCAL_SEASONALITY_PREFIXES,
    KEY_HOLIDAYS,
    MACRO_CONTROLS,
    fit_ridge_baseline,
)
from src.transforms import (
    CHANNEL_LABELS,
    CHANNEL_SOURCE_COLS,
    CHANNELS,
    geometric_adstock,
    logistic_saturation,
    marginal_roas,
    saturation_level_pct,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "mmm_stan_data.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def _geometric_adstock_pt(
    x_mat: pt.TensorVariable,
    alpha: pt.TensorVariable,
    n_weeks: int,
    l_max: int = 8,
) -> pt.TensorVariable:
    """Vectorized causal geometric adstock in PyTensor (no scan overhead)."""
    lags = pt.arange(l_max, dtype="float64")[:, None]
    weights = alpha[None, :] ** lags
    weights = weights / pt.sum(weights, axis=0, keepdims=True)

    n_channels = x_mat.shape[1]
    pad = pt.zeros((l_max - 1, n_channels), dtype="float64")
    x_pad = pt.concatenate([pad, x_mat], axis=0)

    out = pt.zeros((n_weeks, n_channels), dtype="float64")
    for k in range(l_max):
        start = l_max - 1 - k
        out = out + weights[k][None, :] * x_pad[start : start + n_weeks]
    return out


def _compute_hdi(samples: np.ndarray, hdi_prob: float = 0.90) -> tuple[float, float]:
    """Compute highest density interval safely across ArviZ 0.x and 1.x."""
    arr = np.asarray(samples, dtype=float).ravel()
    try:
        bounds = az.hdi(arr, prob=hdi_prob)
    except TypeError:
        bounds = az.hdi(arr, hdi_prob=hdi_prob)
    if hasattr(bounds, "values"):
        bounds = np.asarray(bounds.values, dtype=float)
    else:
        bounds = np.asarray(bounds, dtype=float)
    return float(bounds[0]), float(bounds[1])


def _extract_diagnostics(
    idata: az.InferenceData,
    chains: int,
    draws: int,
    tune: int,
) -> dict:
    """Extract MCMC convergence diagnostics compatible with ArviZ 1.x."""
    summary_df = az.summary(
        idata,
        var_names=["alpha", "lam", "beta", "intercept", "sigma"],
    )
    r_hat_col = "r_hat" if "r_hat" in summary_df.columns else "rhat"
    r_hat_max = float(np.nanmax(summary_df[r_hat_col].to_numpy(dtype=float)))

    if "ess_bulk" in summary_df.columns:
        ess_min = float(np.nanmin(summary_df["ess_bulk"].to_numpy(dtype=float)))
    elif "ess_tail" in summary_df.columns:
        ess_min = float(np.nanmin(summary_df["ess_tail"].to_numpy(dtype=float)))
    else:
        ess_min = float("nan")

    divergences = 0
    if hasattr(idata, "sample_stats") and "diverging" in idata.sample_stats:
        divergences = int(np.sum(idata.sample_stats["diverging"].to_numpy()))

    return {
        "r_hat_max": round(r_hat_max, 4),
        "ess_min": round(ess_min, 1),
        "divergences": divergences,
        "chains": chains,
        "draws": draws,
        "tune": tune,
    }


def _build_fourier_basis(t: np.ndarray, n_order: int = 3, period: float = 52.1775) -> np.ndarray:
    phase = 2.0 * np.pi * t / period
    cols = []
    for k in range(1, n_order + 1):
        cols.append(np.sin(k * phase))
        cols.append(np.cos(k * phase))
    return np.column_stack(cols)


def train_and_evaluate(
    chains: int = 4,
    tune: int = 700,
    draws: int = 700,
    target_accept: float = 0.95,
    random_seed: int = 42,
    train_weeks: int = 183,
    l_max: int = 8,
) -> dict:
    """Fit Bayesian MMM on real retail data, validate on holdout, and export artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values("wk_strt_dt").reset_index(drop=True)

    n_weeks = len(df)
    test_weeks = n_weeks - train_weeks
    n_channels = len(CHANNELS)

    # 1. Fit RidgeCV baseline on identical temporal split and controls
    baseline_res = fit_ridge_baseline(df, train_weeks=train_weeks, n_order=3)

    # 2. Prepare scaled target & spend arrays (no target leakage from holdout)
    y_raw = df["sales"].to_numpy(dtype=float)
    revenue_scale = float(np.max(y_raw[:train_weeks]))
    y_train_scaled = y_raw[:train_weeks] / revenue_scale

    spend_cols = [CHANNEL_SOURCE_COLS[ch] for ch in CHANNELS]
    spend_raw = df[spend_cols].to_numpy(dtype=float)
    spend_scales_arr = np.maximum(np.max(spend_raw[:train_weeks], axis=0), 1.0)
    spend_scaled = spend_raw / spend_scales_arr[None, :]
    spend_scales = {ch: float(spend_scales_arr[i]) for i, ch in enumerate(CHANNELS)}

    # 3. Seasonality, trend, macro & holiday controls (standardized on train split)
    t = np.arange(n_weeks, dtype=float)
    t_norm = t / float(n_weeks - 1)
    fourier = _build_fourier_basis(t, n_order=3)

    macro_raw = df[list(MACRO_CONTROLS)].to_numpy(dtype=float)
    macro_mu = macro_raw[:train_weeks].mean(axis=0)
    macro_sd = np.maximum(macro_raw[:train_weeks].std(axis=0), 1e-6)
    macro_z = (macro_raw - macro_mu[None, :]) / macro_sd[None, :]

    holiday_cols = [c for c in KEY_HOLIDAYS if c in df.columns]
    fiscal_cols = [c for c in df.columns if c.startswith(FISCAL_SEASONALITY_PREFIXES)]
    control_dummy_cols = holiday_cols + fiscal_cols
    holiday_mat = df[control_dummy_cols].to_numpy(dtype=float)

    # Channel-specific weakly informative Beta priors encoding media carryover physics
    # Order: dm, sem, nsp, on, vidtr, audtr, so, inst
    alpha_prior_a = np.array([3.5, 1.5, 3.0, 2.0, 5.5, 3.5, 2.5, 2.0])
    alpha_prior_b = np.array([6.5, 8.5, 7.0, 8.0, 4.5, 6.5, 7.5, 8.0])

    with pm.Model(
        coords={
            "channel": CHANNELS,
            "fourier": np.arange(fourier.shape[1]),
            "macro": list(MACRO_CONTROLS),
            "holiday": control_dummy_cols,
        }
    ) as model:
        intercept = pm.Normal("intercept", mu=0.30, sigma=0.15)
        trend_coef = pm.Normal("trend_coef", mu=0.0, sigma=0.08)
        fourier_coef = pm.Normal("fourier_coef", mu=0.0, sigma=0.08, dims="fourier")
        macro_coef = pm.Normal("macro_coef", mu=0.0, sigma=0.06, dims="macro")
        holiday_coef = pm.Normal("holiday_coef", mu=0.0, sigma=0.12, dims="holiday")

        alpha = pm.Beta("alpha", alpha=alpha_prior_a, beta=alpha_prior_b, dims="channel")
        lam = pm.LogNormal("lam", mu=np.log(2.0), sigma=0.45, dims="channel")
        # Media spend is ~2.15% of total retail revenue; HalfNormal(0.05) stays weakly informative
        beta = pm.HalfNormal("beta", sigma=0.05, dims="channel")

        x_pt = pt.as_tensor_variable(spend_scaled)
        x_ad = _geometric_adstock_pt(x_pt, alpha, n_weeks=n_weeks, l_max=l_max)
        x_sat = pt.tanh(0.5 * lam[None, :] * x_ad)
        media_mat = beta[None, :] * x_sat

        base_all = (
            intercept
            + trend_coef * t_norm
            + pt.dot(fourier, fourier_coef)
            + pt.dot(macro_z, macro_coef)
            + pt.dot(holiday_mat, holiday_coef)
        )
        mu_all = base_all + pt.sum(media_mat, axis=1)

        sigma = pm.HalfNormal("sigma", sigma=0.05)
        pm.Normal("y_obs", mu=mu_all[:train_weeks], sigma=sigma, observed=y_train_scaled)

        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            target_accept=target_accept,
            random_seed=random_seed,
            progressbar=False,
        )

    # 4. Extract posterior draws
    post = idata.posterior
    alpha_draws = post["alpha"].to_numpy().reshape(-1, n_channels)
    lam_draws = post["lam"].to_numpy().reshape(-1, n_channels)
    beta_draws = post["beta"].to_numpy().reshape(-1, n_channels)

    intercept_draws = post["intercept"].to_numpy().reshape(-1)
    trend_draws = post["trend_coef"].to_numpy().reshape(-1)
    fourier_draws = post["fourier_coef"].to_numpy().reshape(-1, fourier.shape[1])
    macro_draws = post["macro_coef"].to_numpy().reshape(-1, len(MACRO_CONTROLS))
    holiday_draws = post["holiday_coef"].to_numpy().reshape(-1, len(control_dummy_cols))

    n_total_draws = alpha_draws.shape[0]

    # 5. Posterior predictive decomposition
    base_mean = (
        np.mean(
            intercept_draws[:, None]
            + trend_draws[:, None] * t_norm[None, :]
            + fourier_draws @ fourier.T
            + macro_draws @ macro_z.T
            + holiday_draws @ holiday_mat.T,
            axis=0,
        )
        * revenue_scale
    )

    channel_contrib_draws = np.zeros((n_total_draws, n_weeks, n_channels), dtype=float)
    for d in range(n_total_draws):
        for c in range(n_channels):
            x_ad_d = geometric_adstock(
                spend_scaled[:, c],
                alpha=float(alpha_draws[d, c]),
                l_max=l_max,
            )
            x_sat_d = logistic_saturation(x_ad_d, lam=float(lam_draws[d, c]))
            channel_contrib_draws[d, :, c] = revenue_scale * beta_draws[d, c] * x_sat_d

    channel_contrib_mean = channel_contrib_draws.mean(axis=0)
    predicted_revenue = base_mean + channel_contrib_mean.sum(axis=1)

    # 6. Out-of-sample holdout metrics (last 26 weeks)
    y_test = y_raw[train_weeks:]
    mmm_test_preds = predicted_revenue[train_weeks:]
    mmm_test_mape = float(np.mean(np.abs((y_test - mmm_test_preds) / y_test)) * 100.0)
    mmm_test_rmse = float(root_mean_squared_error(y_test, mmm_test_preds))
    mmm_test_r2 = float(r2_score(y_test, mmm_test_preds))

    mape_improvement_pct = (
        (baseline_res["test_mape"] - mmm_test_mape)
        / max(baseline_res["test_mape"], 1e-9)
        * 100.0
    )
    rmse_improvement_pct = (
        (baseline_res["test_rmse"] - mmm_test_rmse)
        / max(baseline_res["test_rmse"], 1e-9)
        * 100.0
    )

    # 7. Per-channel summary statistics
    recent_window = min(13, n_weeks)
    current_weekly_spend = {
        ch: round(float(np.mean(spend_raw[-recent_window:, i])), 2)
        for i, ch in enumerate(CHANNELS)
    }
    total_weekly_spend = round(float(sum(current_weekly_spend.values())), 2)
    total_media_rev = float(channel_contrib_mean.sum())

    channel_params: dict[str, dict] = {}
    for i, ch in enumerate(CHANNELS):
        a_low, a_high = _compute_hdi(alpha_draws[:, i])
        l_low, l_high = _compute_hdi(lam_draws[:, i])
        b_low, b_high = _compute_hdi(beta_draws[:, i])

        a_mean = float(np.mean(alpha_draws[:, i]))
        l_mean = float(np.mean(lam_draws[:, i]))
        b_mean = float(np.mean(beta_draws[:, i]))

        tot_spend = float(spend_raw[:, i].sum())
        tot_contrib = float(channel_contrib_mean[:, i].sum())
        roas_draws = channel_contrib_draws[:, :, i].sum(axis=1) / max(tot_spend, 1e-9)
        roas_low, roas_high = _compute_hdi(roas_draws)

        cur_spend = current_weekly_spend[ch]
        mroas = marginal_roas(cur_spend, b_mean, l_mean, spend_scales[ch], revenue_scale)
        sat_pct = saturation_level_pct(cur_spend, l_mean, spend_scales[ch])

        channel_params[ch] = {
            "alpha_mean": round(a_mean, 4),
            "alpha_hdi_low": round(a_low, 4),
            "alpha_hdi_high": round(a_high, 4),
            "lam_mean": round(l_mean, 4),
            "lam_hdi_low": round(l_low, 4),
            "lam_hdi_high": round(l_high, 4),
            "beta_mean": round(b_mean, 6),
            "beta_hdi_low": round(b_low, 6),
            "beta_hdi_high": round(b_high, 6),
            "spend_scale": round(spend_scales[ch], 2),
            "total_spend": round(tot_spend, 2),
            "total_contribution": round(tot_contrib, 2),
            "contribution_share": round(tot_contrib / max(total_media_rev, 1e-9), 4),
            "avg_roas": round(tot_contrib / max(tot_spend, 1e-9), 4),
            "avg_roas_hdi_low": round(roas_low, 4),
            "avg_roas_hdi_high": round(roas_high, 4),
            "marginal_roas": round(mroas, 4),
            "saturation_pct": round(sat_pct, 2),
        }

    # 8. Diagnostics & residual checks
    diagnostics = _extract_diagnostics(idata, chains=chains, draws=draws, tune=tune)
    residuals_train = y_raw[:train_weeks] - predicted_revenue[:train_weeks]
    residuals_test = y_test - mmm_test_preds
    diagnostics["train_mape"] = round(
        float(np.mean(np.abs(residuals_train / y_raw[:train_weeks])) * 100.0), 4
    )
    diagnostics["test_bias_pct"] = round(
        float(np.mean(residuals_test / y_test) * 100.0), 4
    )

    # 9. Macro control effect summary (revenue impact per +1 SD shift)
    control_effects = {}
    for j, col in enumerate(MACRO_CONTROLS):
        low, high = _compute_hdi(macro_draws[:, j] * revenue_scale)
        control_effects[col] = {
            "mean_usd_per_sd": round(float(np.mean(macro_draws[:, j]) * revenue_scale), 2),
            "hdi_low": round(low, 2),
            "hdi_high": round(high, 2),
        }

    # 10. Persist lightweight artifacts
    weekly_contrib_path = ARTIFACTS_DIR / "weekly_contributions.csv"
    posterior_draws_path = ARTIFACTS_DIR / "posterior_draws.npz"
    model_comparison_path = ARTIFACTS_DIR / "model_comparison.csv"
    summary_path = ARTIFACTS_DIR / "mmm_summary.json"

    weekly_df = pd.DataFrame(
        {
            "date_week": df["wk_strt_dt"],
            "actual_revenue": np.round(y_raw, 2),
            "predicted_revenue": np.round(predicted_revenue, 2),
            "base": np.round(base_mean, 2),
            **{ch: np.round(channel_contrib_mean[:, i], 2) for i, ch in enumerate(CHANNELS)},
            "is_test": (np.arange(n_weeks) >= train_weeks).astype(int),
        }
    )
    weekly_df.to_csv(weekly_contrib_path, index=False)

    np.savez_compressed(
        posterior_draws_path,
        beta=beta_draws,
        lam=lam_draws,
        alpha=alpha_draws,
        channels=np.array(CHANNELS),
        spend_scales=spend_scales_arr,
        revenue_scale=np.array(revenue_scale, dtype=float),
    )

    comp_df = pd.DataFrame(
        [
            {
                "model": "RidgeCV Baseline",
                "train_weeks": train_weeks,
                "test_weeks": test_weeks,
                "test_mape_pct": baseline_res["test_mape"],
                "test_rmse": baseline_res["test_rmse"],
                "test_r2": baseline_res["test_r2"],
            },
            {
                "model": "Bayesian MMM (PyMC)",
                "train_weeks": train_weeks,
                "test_weeks": test_weeks,
                "test_mape_pct": round(mmm_test_mape, 4),
                "test_rmse": round(mmm_test_rmse, 2),
                "test_r2": round(mmm_test_r2, 4),
            },
        ]
    )
    comp_df.to_csv(model_comparison_path, index=False)

    summary = {
        "model_name": "Bayesian MMM (PyMC Adstock + Logistic Saturation)",
        "dataset_name": "Public US Multi-Channel Retail Dataset (sibylhe/mmm_stan)",
        "dataset_source": "https://github.com/sibylhe/mmm_stan/blob/main/data.csv",
        "dataset_notes": (
            "Anonymized real-world retail time series (209 weeks, 599-719 stores, "
            "$22.58B total sales, 8 core paid channels representing 99.05% of media spend). "
            "Excluded ultra-low-spend channels mdsp_auddig ($0.80M) and mdsp_viddig ($3.87M)."
        ),
        "date_range": [str(df["wk_strt_dt"].iloc[0]), str(df["wk_strt_dt"].iloc[-1])],
        "n_weeks": n_weeks,
        "train_weeks": train_weeks,
        "test_weeks": test_weeks,
        "channels": CHANNELS,
        "channel_labels": CHANNEL_LABELS,
        "currency": "USD",
        "revenue_scale": round(revenue_scale, 2),
        "total_revenue": round(float(y_raw.sum()), 2),
        "predicted_total_revenue": round(float(predicted_revenue.sum()), 2),
        "base_revenue": round(float(base_mean.sum()), 2),
        "media_revenue": round(total_media_rev, 2),
        "residual_revenue": round(float(y_raw.sum() - predicted_revenue.sum()), 2),
        "current_weekly_spend": current_weekly_spend,
        "total_weekly_spend": total_weekly_spend,
        "channel_params": channel_params,
        "control_effects": control_effects,
        "diagnostics": diagnostics,
        "validation": {
            "baseline_test_mape": baseline_res["test_mape"],
            "baseline_test_rmse": baseline_res["test_rmse"],
            "baseline_test_r2": baseline_res["test_r2"],
            "mmm_test_mape": round(mmm_test_mape, 4),
            "mmm_test_rmse": round(mmm_test_rmse, 2),
            "mmm_test_r2": round(mmm_test_r2, 4),
            "mape_improvement_pct": round(mape_improvement_pct, 2),
            "rmse_improvement_pct": round(rmse_improvement_pct, 2),
        },
        "ground_truth_recovery": {},
        "weekly_contributions_file": "artifacts/weekly_contributions.csv",
        "posterior_draws_file": "artifacts/posterior_draws.npz",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Dataset: {DATA_PATH.name} ({n_weeks} weeks, {n_channels} channels)")
    print(f"Saved artifacts to {ARTIFACTS_DIR}")
    print(
        f"Diagnostics: r_hat_max={diagnostics['r_hat_max']}, "
        f"ess_min={diagnostics['ess_min']}, divergences={diagnostics['divergences']}"
    )
    print(
        f"Holdout MAPE: RidgeCV={baseline_res['test_mape']:.2f}% vs "
        f"MMM={mmm_test_mape:.2f}% ({mape_improvement_pct:+.1f}%)"
    )
    print(
        f"Holdout RMSE: RidgeCV=${baseline_res['test_rmse']:,.0f} vs "
        f"MMM=${mmm_test_rmse:,.0f} ({rmse_improvement_pct:+.1f}%)"
    )
    print(
        f"Holdout R2:   RidgeCV={baseline_res['test_r2']:.4f} vs MMM={mmm_test_r2:.4f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bayesian MMM on real retail data.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (draws=250, tune=250).")
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--draws", type=int, default=700)
    parser.add_argument("--tune", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    draws = 250 if args.quick else args.draws
    tune = 250 if args.quick else args.tune
    train_and_evaluate(chains=args.chains, tune=tune, draws=draws, random_seed=args.seed)


if __name__ == "__main__":
    main()
