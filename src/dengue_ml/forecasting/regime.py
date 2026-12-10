"""Regime detection for interruption-like drops (COVID-style adaptation).

Normal periods keep the hybrid champion. When the latest observed week looks
like an abrupt crash vs recent history, next-week forecasts shrink harder
toward lag-1 persistence so the model adapts immediately without retraining.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Abrupt drop vs recent median → interruption-like regime.
DEFAULT_LOOKBACK_WEEKS = 8
DEFAULT_DROP_RATIO = 0.5  # flag if latest < ratio * median(lookback excluding latest)
DEFAULT_ABNORMAL_H1_BLEND = 0.95  # persistence-heavy at h=1 when abnormal
DEFAULT_NORMAL_H1_BLEND = 0.7  # hybrid champion blend


def is_interruption_like(
    history_cases: pd.Series | np.ndarray,
    *,
    lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS,
    drop_ratio: float = DEFAULT_DROP_RATIO,
) -> bool:
    """
    True when the latest observed level is an abrupt drop vs recent median.

    history_cases: past values ending at the forecast origin (inclusive),
    oldest → newest. Needs at least lookback_weeks+1 points.
    """
    y = np.asarray(history_cases, dtype=float)
    y = y[np.isfinite(y)]
    if lookback_weeks < 2:
        raise ValueError("lookback_weeks must be >= 2")
    if drop_ratio <= 0 or drop_ratio >= 1:
        raise ValueError("drop_ratio must be in (0, 1)")
    if len(y) < lookback_weeks + 1:
        return False
    latest = float(y[-1])
    window = y[-(lookback_weeks + 1) : -1]
    baseline = float(np.median(window))
    if baseline <= 0:
        # Quiet series: treat a rise from zeros as normal; only flag if we had
        # meaningful activity then crashed to ~0.
        return False
    return latest < drop_ratio * baseline


def detect_unit_regime(
    train_unit: pd.DataFrame,
    *,
    value_col: str = "cases",
    lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS,
    drop_ratio: float = DEFAULT_DROP_RATIO,
) -> str:
    """Return 'abnormal' or 'normal' for one unit's history through origin."""
    series = train_unit.sort_values("start_date", kind="mergesort")[value_col]
    if is_interruption_like(
        series, lookback_weeks=lookback_weeks, drop_ratio=drop_ratio
    ):
        return "abnormal"
    return "normal"


def h1_blend_for_regime(
    regime: str,
    *,
    normal_blend: float = DEFAULT_NORMAL_H1_BLEND,
    abnormal_blend: float = DEFAULT_ABNORMAL_H1_BLEND,
) -> float:
    """LightGBM↔naïve blend at h=1 given detected regime."""
    if regime == "abnormal":
        return float(np.clip(abnormal_blend, 0.0, 1.0))
    return float(np.clip(normal_blend, 0.0, 1.0))
