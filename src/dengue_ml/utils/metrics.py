"""Forecast accuracy metrics (ADR 002 rolling-origin; ADR 010 walk-forward suite)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _finite_pair(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return None
    return yt[mask], yp[mask]


def mae(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    pair = _finite_pair(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    return float(np.mean(np.abs(yt - yp)))


def mse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Mean squared error (ADR 010)."""
    pair = _finite_pair(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    return float(np.mean((yt - yp) ** 2))


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    pair = _finite_pair(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def rmsle(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """
    Root mean squared logarithmic error on non-negative counts (ADR 010).

    Uses ``log1p`` so zeros are valid. Pairs with any negative finite value
    are dropped (case counts should be ≥ 0).
    """
    pair = _finite_pair(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    nonneg = (yt >= 0.0) & (yp >= 0.0)
    if not nonneg.any():
        return float("nan")
    yt = yt[nonneg]
    yp = yp[nonneg]
    return float(np.sqrt(np.mean((np.log1p(yt) - np.log1p(yp)) ** 2)))


def r2(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """
    Coefficient of determination (ADR 010).

    Returns NaN when residual variance is undefined (no finite pairs) or when
    total sum of squares is zero (constant ``y_true``) unless predictions are
    exact (then 1.0).
    """
    pair = _finite_pair(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else float("nan")
    return float(1.0 - ss_res / ss_tot)


def walk_forward_metric_suite(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float]:
    """Report ADR 010 metrics separately (no blended score)."""
    return {
        "mae": mae(y_true, y_pred),
        "mse": mse(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "rmsle": rmsle(y_true, y_pred),
        "r2": r2(y_true, y_pred),
    }


def mase(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_train: pd.Series | np.ndarray,
    *,
    seasonality: int = 1,
) -> float:
    """
    Mean Absolute Scaled Error.

    Scale = MAE of a seasonal naïve forecast on the training window
    (lag = seasonality; use 1 for ordinary naïve).

    Seasonal differences are taken on the original time index: only pairs
    (y_t, y_{t-m}) where both values are finite contribute to the scale.
    """
    if seasonality < 1:
        raise ValueError("seasonality must be >= 1")

    err = mae(y_true, y_pred)
    yt = np.asarray(y_train, dtype=float)
    # Need at least two seasonal cycles of length for a stable in-sample scale.
    if len(yt) < 2 * seasonality:
        return float("nan")

    curr = yt[seasonality:]
    prev = yt[:-seasonality]
    pair_ok = np.isfinite(curr) & np.isfinite(prev)
    # Require enough aligned pairs (at least one full season of diffs).
    if int(pair_ok.sum()) < seasonality:
        return float("nan")

    scale = float(np.mean(np.abs(curr[pair_ok] - prev[pair_ok])))
    if scale == 0.0:
        return float("nan") if err != 0.0 else 0.0
    return float(err / scale)
