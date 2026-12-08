"""Naïve and seasonal-naïve baselines for weekly case counts (ADR 002)."""

from __future__ import annotations

import pandas as pd

# Sri Lanka epi weeks ≈ annual seasonality
DEFAULT_SEASONALITY = 52


def naive_forecast_column(
    cases: pd.Series,
    *,
    lag: int = 1,
) -> pd.Series:
    """One-step naïve: ŷ_t = y_{t-lag} (aligned on the same index)."""
    if lag < 1:
        raise ValueError("lag must be >= 1")
    return cases.shift(lag)


def seasonal_naive_forecast_column(
    cases: pd.Series,
    *,
    seasonality: int = DEFAULT_SEASONALITY,
) -> pd.Series:
    """Seasonal naïve: ŷ_t = y_{t-seasonality}."""
    return naive_forecast_column(cases, lag=seasonality)


def add_baseline_forecasts(
    df: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    seasonality: int = DEFAULT_SEASONALITY,
) -> pd.DataFrame:
    """
    Attach per-series baseline predictions as columns.

    - pred_naive: lag-1
    - pred_seasonal_naive: lag-seasonality (default 52)
    """
    # Reset index after sort so groupby.shift assigns by position, not stale labels.
    out = (
        df.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    grouped = out.groupby(group_col, sort=False)[value_col]
    out["pred_naive"] = grouped.shift(1)
    out["pred_seasonal_naive"] = grouped.shift(seasonality)
    return out
