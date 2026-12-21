"""Temporal train/test split Ridge regression baseline for the real retail MMM dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.transforms import CHANNELS

MACRO_CONTROLS: tuple[str, ...] = (
    "me_ics_all",
    "me_gas_dpg",
    "st_ct",
    "mrkdn_pdm",
    "mrkdn_valadd_edw",
    "va_pub_0.15",
    "va_pub_0.2",
    "va_pub_0.25",
    "va_pub_0.3",
)

KEY_HOLIDAYS: tuple[str, ...] = (
    "hldy_Black Friday",
    "hldy_Cyber Monday",
    "hldy_Thanksgiving",
    "hldy_Pre Thanksgiving",
    "hldy_Christmas Eve",
    "hldy_Green Monday",
    "hldy_Day after Christmas",
    "hldy_Mother's Day",
    "hldy_Valentine's Day",
    "hldy_Easter",
    "hldy_July 4th",
    "hldy_Labor Day",
    "hldy_Memorial Day",
    "hldy_Presidents Day",
    "hldy_Prime Day",
)

FISCAL_SEASONALITY_PREFIXES: tuple[str, ...] = ("seas_prd_", "seas_week_")


def _build_features(df: pd.DataFrame, n_order: int = 3) -> np.ndarray:
    """Build log-media + Fourier seasonality + macro/holiday control matrix."""
    n_total = len(df)
    t = np.arange(n_total, dtype=float)
    t_norm = t / max(float(n_total - 1), 1.0)
    phase = 2.0 * np.pi * t / 52.1775

    features: list[np.ndarray] = [t_norm]
    for ch in CHANNELS:
        col = f"mdsp_{ch}" if f"mdsp_{ch}" in df.columns else ch
        features.append(np.log1p(np.maximum(df[col].to_numpy(dtype=float), 0.0)))

    for k in range(1, n_order + 1):
        features.append(np.sin(k * phase))
        features.append(np.cos(k * phase))

    for col in MACRO_CONTROLS + KEY_HOLIDAYS:
        if col in df.columns:
            features.append(df[col].to_numpy(dtype=float))

    for col in df.columns:
        if col.startswith(FISCAL_SEASONALITY_PREFIXES):
            features.append(df[col].to_numpy(dtype=float))

    return np.column_stack(features)


def fit_ridge_baseline(
    df: pd.DataFrame,
    train_weeks: int = 183,
    n_order: int = 3,
) -> dict:
    """Fit a RidgeCV baseline on the first ``train_weeks`` rows.

    Uses identical temporal split and control variables as the Bayesian MMM,
    without adstock carryover or saturation curves.
    """
    X = _build_features(df, n_order=n_order)
    target_col = "sales" if "sales" in df.columns else "revenue"
    y = df[target_col].to_numpy(dtype=float)

    X_train, X_test = X[:train_weeks], X[train_weeks:]
    y_train, y_test = y[:train_weeks], y[train_weeks:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    alphas = np.logspace(-2, 4, 25)
    model = RidgeCV(alphas=alphas)
    model.fit(X_train_s, y_train)

    train_preds = model.predict(X_train_s)
    test_preds = model.predict(X_test_s)

    test_mape = float(np.mean(np.abs((y_test - test_preds) / y_test)) * 100.0)
    test_rmse = float(root_mean_squared_error(y_test, test_preds))
    test_r2 = float(r2_score(y_test, test_preds))

    return {
        "model_name": "RidgeCV Baseline (No Adstock/Saturation)",
        "alpha": float(model.alpha_),
        "test_mape": round(test_mape, 4),
        "test_rmse": round(test_rmse, 2),
        "test_r2": round(test_r2, 4),
        "train_preds": train_preds,
        "test_preds": test_preds,
    }
