"""Case and weather features for forecasting (ADR 002).

Weather joins are week-aligned to the case panel. Lags / rolling windows only
use information available at week t (never future weather).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LAGS = (1, 2, 3, 4, 52)
DEFAULT_ROLLING_WINDOWS = (4, 8, 12)
DEFAULT_WEATHER_LAGS = (0, 1, 2, 4)
DEFAULT_WEATHER_ROLLING_WINDOWS = (4,)
WEATHER_VALUE_COLS = ("rainfall_mm", "temp_c", "humidity_pct")
DEFAULT_NEIGHBOR_K = 3
DEFAULT_NEIGHBOR_LAGS = (1, 2)
_DEFAULT_CENTROIDS = (
    Path(__file__).resolve().parents[3] / "data" / "reference" / "rdhs_centroids.csv"
)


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


def load_rdhs_centroids(path: str | Path | None = None) -> pd.DataFrame:
    """Load RDHS HQ lat/lon used for neighbor spatial features."""
    csv_path = Path(path) if path is not None else _DEFAULT_CENTROIDS
    df = pd.read_csv(csv_path)
    required = {"rdhs_code", "latitude", "longitude"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Centroids missing columns: {missing}")
    return df.loc[:, ["rdhs_code", "latitude", "longitude"]].copy()


def _haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    """Great-circle distance in km (vectorized over lat1/lon1)."""
    r = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = (
        np.sin(dphi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r * np.arcsin(np.sqrt(a))


def build_neighbor_map(
    centroids: pd.DataFrame,
    *,
    k: int = DEFAULT_NEIGHBOR_K,
    group_col: str = "rdhs_code",
) -> dict[str, list[str]]:
    """k nearest other RDHS units by HQ centroid distance."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    codes = centroids[group_col].astype(str).tolist()
    lats = centroids["latitude"].to_numpy(dtype=float)
    lons = centroids["longitude"].to_numpy(dtype=float)
    neighbors: dict[str, list[str]] = {}
    for i, code in enumerate(codes):
        dist = _haversine_km(lats, lons, float(lats[i]), float(lons[i]))
        dist[i] = np.inf
        order = np.argsort(dist)[:k]
        neighbors[code] = [codes[j] for j in order]
    return neighbors


def add_neighbor_case_lags(
    df: pd.DataFrame,
    *,
    k: int = DEFAULT_NEIGHBOR_K,
    lags: tuple[int, ...] = DEFAULT_NEIGHBOR_LAGS,
    group_col: str = "rdhs_code",
    centroids_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Mean of k nearest neighbors' cases_lag_* on the same week (leak-free).

    Uses already-shifted case lags, so neighbor values at t only see y(t-lag).
    """
    needed = [f"cases_lag_{lag}" for lag in lags]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Run add_case_lags before neighbor features; missing {missing}")

    out = df.copy()
    centroids = load_rdhs_centroids(centroids_path)
    neighbor_ids = build_neighbor_map(centroids, k=k, group_col=group_col)
    dates = out["start_date"]

    for lag in lags:
        col = f"cases_lag_{lag}"
        # (rdhs, date) -> lag value
        lookup = out.set_index([group_col, "start_date"])[col]
        values = np.full(len(out), np.nan, dtype=float)
        for i, (code, date) in enumerate(
            zip(out[group_col].astype(str), dates, strict=True)
        ):
            neigh = neighbor_ids.get(code, [])
            if not neigh:
                continue
            vals = []
            for ncode in neigh:
                try:
                    v = lookup.loc[(ncode, date)]
                except KeyError:
                    continue
                if pd.notna(v):
                    vals.append(float(v))
            if vals:
                values[i] = float(np.mean(vals))
        out[f"neighbor_cases_lag_{lag}"] = values
    return out


def build_case_feature_frame(
    df: pd.DataFrame,
    *,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    neighbor_k: int = DEFAULT_NEIGHBOR_K,
    neighbor_lags: tuple[int, ...] = DEFAULT_NEIGHBOR_LAGS,
    centroids_path: str | Path | None = None,
) -> pd.DataFrame:
    """Calendar + lag + rolling + change/outbreak + neighbor lags (leak-free)."""
    out = add_calendar_features(df)
    out = add_case_lags(out, lags=lags)
    out = add_rolling_case_features(out, windows=rolling_windows)
    out = add_change_and_outbreak_features(out)
    out = add_neighbor_case_lags(
        out,
        k=neighbor_k,
        lags=neighbor_lags,
        centroids_path=centroids_path,
    )
    return out


def load_processed_weekly_weather(path: str | Path) -> pd.DataFrame:
    """Load weekly RDHS weather written by the NASA POWER ingest."""
    df = pd.read_csv(path, parse_dates=["start_date", "end_date"])
    required = {
        "rdhs_code",
        "start_date",
        "end_date",
        "rainfall_mm",
        "temp_c",
        "humidity_pct",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing weather columns: {missing}")
    return df.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(
        drop=True
    )


def join_weekly_weather(
    cases: pd.DataFrame,
    weather: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
) -> pd.DataFrame:
    """
    Attach same-week weather to the case panel by rdhs_code + year/week/start_date.

    No forward fill: unmatched weeks stay NaN.
    """
    keys = [group_col, "year", "week", "start_date"]
    weather_cols = [*keys, *WEATHER_VALUE_COLS]
    missing_w = [c for c in weather_cols if c not in weather.columns]
    if missing_w:
        raise ValueError(f"Weather frame missing columns: {missing_w}")
    missing_c = [c for c in keys if c not in cases.columns]
    if missing_c:
        raise ValueError(f"Case frame missing join keys: {missing_c}")
    w = weather.loc[:, weather_cols].drop_duplicates(subset=keys, keep="last")
    out = cases.merge(w, on=keys, how="left", validate="many_to_one")
    return out


def add_weather_lags(
    df: pd.DataFrame,
    *,
    lags: tuple[int, ...] = DEFAULT_WEATHER_LAGS,
    value_cols: tuple[str, ...] = WEATHER_VALUE_COLS,
    group_col: str = "rdhs_code",
) -> pd.DataFrame:
    """
    Within-series weather lags. Lag 0 is the same week as the row (known at t);
    lag k>0 is weather from week t-k only.
    """
    missing = [c for c in value_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Join weather before lags; missing {missing}")

    out = (
        df.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    for col in value_cols:
        prefix = col.replace("_mm", "").replace("_pct", "").replace("_c", "")
        # rainfall_mm -> rainfall, temp_c -> temp, humidity_pct -> humidity
        if col == "rainfall_mm":
            prefix = "rainfall"
        elif col == "temp_c":
            prefix = "temp"
        elif col == "humidity_pct":
            prefix = "humidity"
        grouped = out.groupby(group_col, sort=False)[col]
        for lag in lags:
            if lag < 0:
                raise ValueError(f"weather lag must be >= 0, got {lag}")
            out[f"{prefix}_lag_{lag}"] = grouped.shift(lag) if lag > 0 else out[col]
    return out


def add_weather_rolling_features(
    df: pd.DataFrame,
    *,
    windows: tuple[int, ...] = DEFAULT_WEATHER_ROLLING_WINDOWS,
    group_col: str = "rdhs_code",
) -> pd.DataFrame:
    """Past-only rolling weather ending at t-1 (shift 1 before rolling)."""
    if "rainfall_mm" not in df.columns or "temp_c" not in df.columns:
        raise ValueError("Join weather before rolling features")

    out = (
        df.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    rain = out.groupby(group_col, sort=False)["rainfall_mm"]
    temp = out.groupby(group_col, sort=False)["temp_c"]
    for window in windows:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        out[f"rainfall_roll_sum_{window}"] = rain.transform(
            lambda s: s.shift(1).rolling(window, min_periods=window).sum()
        )
        out[f"rainfall_roll_mean_{window}"] = rain.transform(
            lambda s: s.shift(1).rolling(window, min_periods=window).mean()
        )
        out[f"temp_roll_mean_{window}"] = temp.transform(
            lambda s: s.shift(1).rolling(window, min_periods=window).mean()
        )
    return out


def weather_feature_columns(
    *,
    lags: tuple[int, ...] = DEFAULT_WEATHER_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_WEATHER_ROLLING_WINDOWS,
) -> tuple[str, ...]:
    """Column names produced by add_weather_lags + add_weather_rolling_features."""
    lag_cols = tuple(
        f"{prefix}_lag_{lag}"
        for prefix in ("rainfall", "temp", "humidity")
        for lag in lags
    )
    roll_cols = tuple(
        name
        for window in rolling_windows
        for name in (
            f"rainfall_roll_sum_{window}",
            f"rainfall_roll_mean_{window}",
            f"temp_roll_mean_{window}",
        )
    )
    return lag_cols + roll_cols


def build_case_weather_feature_frame(
    cases: pd.DataFrame,
    weather: pd.DataFrame,
    *,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    rolling_windows: tuple[int, ...] = DEFAULT_ROLLING_WINDOWS,
    weather_lags: tuple[int, ...] = DEFAULT_WEATHER_LAGS,
    weather_rolling_windows: tuple[int, ...] = DEFAULT_WEATHER_ROLLING_WINDOWS,
    neighbor_k: int = DEFAULT_NEIGHBOR_K,
    neighbor_lags: tuple[int, ...] = DEFAULT_NEIGHBOR_LAGS,
    centroids_path: str | Path | None = None,
) -> pd.DataFrame:
    """Case features plus leak-free weather lags/rolling covariates."""
    out = build_case_feature_frame(
        cases,
        lags=lags,
        rolling_windows=rolling_windows,
        neighbor_k=neighbor_k,
        neighbor_lags=neighbor_lags,
        centroids_path=centroids_path,
    )
    out = join_weekly_weather(out, weather)
    out = add_weather_lags(out, lags=weather_lags)
    out = add_weather_rolling_features(out, windows=weather_rolling_windows)
    return out
