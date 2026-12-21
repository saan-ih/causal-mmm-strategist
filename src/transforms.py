"""Pure NumPy/SciPy media transformation and response functions for MMM."""

from __future__ import annotations

import numpy as np

CHANNELS: list[str] = [
    "dm",
    "sem",
    "nsp",
    "on",
    "vidtr",
    "audtr",
    "so",
    "inst",
]

CHANNEL_LABELS: dict[str, str] = {
    "dm": "Direct Mail",
    "sem": "Paid Search (SEM)",
    "nsp": "Print / Newspaper",
    "on": "Online Display",
    "vidtr": "TV / Traditional Video",
    "audtr": "Radio / Audio",
    "so": "Paid Social",
    "inst": "In-Store Media",
}

CHANNEL_SOURCE_COLS: dict[str, str] = {ch: f"mdsp_{ch}" for ch in CHANNELS}


def geometric_adstock(
    x: np.ndarray,
    alpha: float,
    l_max: int = 8,
    normalize: bool = True,
) -> np.ndarray:
    """Apply causal geometric adstock decay to a 1D spend series.

    Parameters
    ----------
    x:
        1D array of weekly spend values.
    alpha:
        Decay retention rate in [0, 1).
    l_max:
        Maximum carryover lag window length in weeks.
    normalize:
        If True, normalize weights to sum to 1 so steady-state scale is preserved.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D array for adstock, got shape {arr.shape}")
    if l_max < 1:
        raise ValueError(f"l_max must be >= 1, got {l_max}")
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")

    weights = alpha ** np.arange(l_max, dtype=float)
    if normalize:
        weights = weights / weights.sum()

    return np.convolve(arr, weights, mode="full")[: arr.shape[0]]


def logistic_saturation(x: np.ndarray | float, lam: float) -> np.ndarray | float:
    """Apply logistic saturation curve: (1 - exp(-lam * x)) / (1 + exp(-lam * x)).

    Implemented via ``tanh(0.5 * lam * x)`` for numerical stability.
    """
    return np.tanh(0.5 * lam * np.asarray(x, dtype=float))


def channel_response(
    spend: float | np.ndarray,
    beta: float,
    lam: float,
    spend_scale: float,
    revenue_scale: float,
) -> float | np.ndarray:
    """Compute steady-state incremental weekly revenue for a given spend level."""
    scaled = np.asarray(spend, dtype=float) / spend_scale
    resp = revenue_scale * beta * logistic_saturation(scaled, lam)
    if np.isscalar(spend):
        return float(resp)
    return resp


def marginal_roas(
    spend: float,
    beta: float,
    lam: float,
    spend_scale: float,
    revenue_scale: float,
) -> float:
    """Exact analytic derivative d(revenue) / d(spend) at a given weekly spend."""
    u = 0.5 * lam * (float(spend) / spend_scale)
    t = np.tanh(u)
    deriv = revenue_scale * beta * (0.5 * lam / spend_scale) * (1.0 - t * t)
    return float(deriv)


def saturation_level_pct(spend: float, lam: float, spend_scale: float) -> float:
    """Return current saturation percentage in [0, 100]."""
    val = logistic_saturation(float(spend) / spend_scale, lam)
    return float(100.0 * val)
