"""Case-only features for Module 1 baselines (no weather — ADR 002)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 3, 4, 52)


def load_processed_weekly_cases(path: str | Path) -> pd.DataFrame:
    """Load analysis-ready weekly panel written by preprocessing."""
    df = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    required = {"year", "week", "start_date", "end_date", "district", "rdhs_code", "cases"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Processed file missing columns: {missing}")
    return df.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar fields derived from start_date / epi week (no leakage)."""
    out = df.copy()
    out["month"] = out["start_date"].dt.month.astype("int64")
    out["quarter"] = out["start_date"].dt.quarter.astype("int64")
    radians = 2.0 * np.pi * (out["week"].astype("float64") / 52.0)
    out["week_sin"] = np.sin(radians)
    out["week_cos"] = np.cos(radians)
    return out


def add_case_lags(
    df: pd.DataFrame,
    *,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
) -> pd.DataFrame:
    """
    Add within-series case lags. Lag k at time t uses only y(t-k) (past only).
    """
    out = df.sort_values([group_col, "start_date"], kind="mergesort").copy()
    for lag in lags:
        if lag < 1:
            raise ValueError(f"lag must be >= 1, got {lag}")
        out[f"cases_lag_{lag}"] = out.groupby(group_col, sort=False)[value_col].shift(lag)
    return out.reset_index(drop=True)


def build_case_feature_frame(
    df: pd.DataFrame,
    *,
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Calendar + lag features on a cleaned weekly panel."""
    return add_case_lags(add_calendar_features(df), lags=lags)
