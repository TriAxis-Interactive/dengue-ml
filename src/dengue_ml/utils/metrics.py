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
    """
    err = mae(y_true, y_pred)
    yt = np.asarray(y_train, dtype=float)
    yt = yt[np.isfinite(yt)]
    if seasonality < 1:
        raise ValueError("seasonality must be >= 1")
    if len(yt) <= seasonality:
        return float("nan")
    scale = float(np.mean(np.abs(yt[seasonality:] - yt[:-seasonality])))
    if scale == 0.0:
        return float("nan") if err != 0.0 else 0.0
    return float(err / scale)
