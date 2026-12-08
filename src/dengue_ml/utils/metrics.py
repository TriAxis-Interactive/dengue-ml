"""Forecast accuracy metrics for case-count baselines (ADR 002)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(yt[mask] - yp[mask])))


def rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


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
