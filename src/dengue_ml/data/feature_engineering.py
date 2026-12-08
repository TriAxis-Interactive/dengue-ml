"""Case-only features for Module 1 baselines (no weather — ADR 002)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 3, 4, 52)
DEFAULT_ROLLING_WINDOWS = (4, 8, 12)


def load_processed_weekly_cases(path: str | Path) -> pd.DataFrame:
    """Load analysis-ready weekly panel written by preprocessing."""
    df = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    required = {"year", "week", "start_date", "end_date", "district", "rdhs_code", "cases"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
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
    """Add within-series case lags. Lag k at time t uses only y(t-k)."""
    # Reset index after sort so groupby.shift assigns by position, not stale labels.
    out = (
        df.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    for lag in lags:
        if lag < 1:
            raise ValueError(f"lag must be >= 1, got {lag}")
        out[f"cases_lag_{lag}"] = out.groupby(group_col, sort=False)[value_col].shift(lag)
    return out


def add_rolling_case_features(
    df: pd.DataFrame,
    *,
    windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
) -> pd.DataFrame:
    """
    Past-only rolling means/std ending at t-1 (shift 1 before rolling).
    """
    # Reset index after sort so groupby.transform assigns by position, not stale labels.
    out = (
        df.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    grouped = out.groupby(group_col, sort=False)[value_col]
    for window in windows:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        out[f"cases_roll_mean_{window}"] = grouped.transform(
            lambda s: s.shift(1).rolling(window, min_periods=window).mean()
        )
        out[f"cases_roll_std_{window}"] = grouped.transform(
            lambda s: s.shift(1).rolling(window, min_periods=window).std(ddof=0)
        )
    return out


def add_change_and_outbreak_features(
    df: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
) -> pd.DataFrame:
    """YoY / WoW changes and a simple outbreak flag from past-only fields."""
    out = df.copy()
    if "cases_lag_1" not in out.columns or "cases_lag_52" not in out.columns:
        raise ValueError("Run add_case_lags before change/outbreak features")
    if "cases_roll_mean_12" not in out.columns:
        raise ValueError("Run add_rolling_case_features before outbreak flag")

    out["cases_wow_change"] = out["cases_lag_1"] - out["cases_lag_2"]
    out["cases_yoy_change"] = out["cases_lag_1"] - out["cases_lag_52"]
    outbreak = out["cases_lag_1"] > (1.5 * out["cases_roll_mean_12"])
    out["outbreak_flag"] = outbreak.fillna(False).astype("int64")
    return out


def build_case_feature_frame(
    df: pd.DataFrame,
    *,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Calendar + lag + rolling + change/outbreak features (leak-free)."""
    out = add_calendar_features(df)
    out = add_case_lags(out, lags=lags)
    out = add_rolling_case_features(out, windows=rolling_windows)
    out = add_change_and_outbreak_features(out)
    return out
