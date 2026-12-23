"""Weekly weather panel for RDHS units (NASA POWER → case-week alignment)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pandas as pd

from dengue_ml.data.weather_nasa_power import (
    DEFAULT_PARAMETERS,
    fetch_power_daily_cached,
    load_rdhs_centroids,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CENTROIDS = REPO_ROOT / "data" / "reference" / "rdhs_centroids.csv"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "raw" / "nasa_power"
DEFAULT_WEEKLY_OUT = REPO_ROOT / "data" / "processed" / "weekly_weather.csv"
DEFAULT_SAMPLE_OUT = REPO_ROOT / "data" / "sample" / "weekly_weather_sample.csv"


def case_week_calendar(cases: pd.DataFrame) -> pd.DataFrame:
    """Unique epi weeks from the cleaned case panel."""
    weeks = (
        cases.loc[:, ["year", "week", "start_date", "end_date"]]
        .drop_duplicates()
        .sort_values("start_date", kind="mergesort")
        .reset_index(drop=True)
    )
    weeks["start_date"] = pd.to_datetime(weeks["start_date"])
    weeks["end_date"] = pd.to_datetime(weeks["end_date"])
    return weeks


def _expand_weeks_to_days(weeks: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day inside each case week."""
    pieces: list[pd.DataFrame] = []
    for week in weeks.itertuples(index=False):
        days = pd.date_range(week.start_date, week.end_date, freq="D")
        pieces.append(
            pd.DataFrame(
                {
                    "date": days,
                    "year": int(week.year),
                    "week": int(week.week),
                    "start_date": pd.Timestamp(week.start_date),
                    "end_date": pd.Timestamp(week.end_date),
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def aggregate_daily_to_case_weeks(
    daily: pd.DataFrame,
    weeks: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate daily POWER rows onto case-panel weeks.

    - rainfall_mm: sum of PRECTOTCORR over [start_date, end_date]
    - temp_c: mean T2M
    - humidity_pct: mean RH2M
    """
    if daily.empty:
        return pd.DataFrame()

    required_daily = {"rdhs_code", "date", "PRECTOTCORR", "T2M", "RH2M"}
    missing = sorted(required_daily - set(daily.columns))
    if missing:
        raise ValueError(f"Daily weather missing columns: {missing}")

    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    w = weeks.copy()
    w["start_date"] = pd.to_datetime(w["start_date"]).dt.normalize()
    w["end_date"] = pd.to_datetime(w["end_date"]).dt.normalize()

    day_cal = _expand_weeks_to_days(w)
    merged = d.merge(day_cal, on="date", how="inner")
    grouped = (
        merged.groupby(
            ["rdhs_code", "year", "week", "start_date", "end_date"],
            sort=True,
            as_index=False,
        )
        .agg(
            rainfall_mm=("PRECTOTCORR", "sum"),
            temp_c=("T2M", "mean"),
            humidity_pct=("RH2M", "mean"),
            n_days=("date", "size"),
        )
    )

    # Keep weeks with no matched days as NaN rows for every RDHS.
    units = sorted(d["rdhs_code"].astype(str).unique())
    grid = w.merge(pd.DataFrame({"rdhs_code": units}), how="cross")
    out = grid.merge(
        grouped,
        on=["rdhs_code", "year", "week", "start_date", "end_date"],
        how="left",
    )
    out["n_days"] = out["n_days"].fillna(0).astype("int64")
    return out.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(
        drop=True
    )


def fetch_daily_weather_for_centroids(
    centroids: pd.DataFrame,
    *,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    pause_s: float = 0.4,
) -> pd.DataFrame:
    """Fetch/cache NASA POWER daily series for every centroid row."""
    parts: list[pd.DataFrame] = []
    with httpx.Client(timeout=120.0) as client:
        for row in centroids.itertuples(index=False):
            print(
                f"NASA POWER {row.rdhs_code} "
                f"({row.latitude:.4f}, {row.longitude:.4f}) "
                f"{pd.Timestamp(start).date()}→{pd.Timestamp(end).date()}"
            )
            daily = fetch_power_daily_cached(
                rdhs_code=str(row.rdhs_code),
                latitude=float(row.latitude),
                longitude=float(row.longitude),
                start=start,
                end=end,
                cache_dir=cache_dir,
                parameters=DEFAULT_PARAMETERS,
                pause_s=pause_s,
                client=client,
            )
            parts.append(daily)
    return pd.concat(parts, ignore_index=True)


def build_weekly_weather(
    cases: pd.DataFrame,
    *,
    centroids_path: str | Path = DEFAULT_CENTROIDS,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    pause_s: float = 0.4,
) -> pd.DataFrame:
    """
    End-to-end: case week calendar → NASA POWER daily → weekly RDHS weather panel.

    Output columns: rdhs_code, year, week, start_date, end_date,
    rainfall_mm, temp_c, humidity_pct, n_days.
    """
    weeks = case_week_calendar(cases)
    if weeks.empty:
        raise ValueError("No case weeks available for weather alignment")
    centroids = load_rdhs_centroids(centroids_path)
    codes_needed = set(cases["rdhs_code"].astype(str).unique())
    missing_codes = sorted(codes_needed - set(centroids["rdhs_code"].astype(str)))
    if missing_codes:
        raise ValueError(f"Centroids missing RDHS codes: {missing_codes}")

    start = weeks["start_date"].min()
    end = weeks["end_date"].max()
    daily = fetch_daily_weather_for_centroids(
        centroids.loc[centroids["rdhs_code"].astype(str).isin(codes_needed)],
        start=start,
        end=end,
        cache_dir=cache_dir,
        pause_s=pause_s,
    )
    return aggregate_daily_to_case_weeks(daily, weeks)


def save_weekly_weather(
    weather: pd.DataFrame,
    path: str | Path,
    *,
    sample_path: str | Path | None = None,
    sample_rows: int = 200,
) -> Path:
    """Write full weekly weather CSV and optional tracked sample."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(out, index=False)
    if sample_path is not None:
        sample = Path(sample_path)
        sample.parent.mkdir(parents=True, exist_ok=True)
        weather.head(sample_rows).to_csv(sample, index=False)
    return out


def build_processed_weekly_weather(
    cases_path: str | Path,
    *,
    out_path: str | Path = DEFAULT_WEEKLY_OUT,
    sample_path: str | Path = DEFAULT_SAMPLE_OUT,
    centroids_path: str | Path = DEFAULT_CENTROIDS,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    pause_s: float = 0.4,
) -> pd.DataFrame:
    """Load cleaned cases, build weekly weather, and persist outputs."""
    cases = pd.read_csv(cases_path, parse_dates=["start_date", "end_date"])
    weather = build_weekly_weather(
        cases,
        centroids_path=centroids_path,
        cache_dir=cache_dir,
        pause_s=pause_s,
    )
    save_weekly_weather(weather, out_path, sample_path=sample_path)
    return weather


def refresh_weekly_weather(cases: pd.DataFrame, path: Path = DEFAULT_WEEKLY_OUT) -> dict:
    """Append only complete, observed weeks. A partial POWER response is retryable."""
    calendar = case_week_calendar(cases)
    codes = set(cases.rdhs_code)
    existing = pd.DataFrame()
    if path.exists():
        existing = pd.read_csv(path, parse_dates=["start_date", "end_date"])
        complete = existing.loc[existing.n_days.eq(7)].dropna(
            subset=["rainfall_mm", "temp_c", "humidity_pct"]
        )
        covered = {start for start, rows in complete.groupby("start_date")
                   if set(rows.rdhs_code) == codes and len(rows) == len(codes)}
        calendar = calendar.loc[~calendar.start_date.isin(covered)]
    if calendar.empty:
        return {"weeks_added": 0}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Incomplete fetches must never be served by the permanent daily cache.
    with TemporaryDirectory(dir=path.parent) as scratch:
        centroids = load_rdhs_centroids(DEFAULT_CENTROIDS)
        daily = fetch_daily_weather_for_centroids(
            centroids.loc[centroids.rdhs_code.isin(codes)],
            start=calendar.start_date.min(), end=calendar.end_date.max(), cache_dir=scratch,
        )
        if daily.duplicated(["rdhs_code", "date"]).any():
            raise ValueError("duplicate POWER date")
        clean = daily.dropna(subset=["PRECTOTCORR", "T2M", "RH2M"])
        fresh = aggregate_daily_to_case_weeks(clean, calendar)
        if (len(fresh) != len(calendar) * len(codes) or set(fresh.rdhs_code) != codes
                or not fresh.n_days.eq(7).all()):
            raise ValueError("incomplete weather; retry after NASA publishes the missing days")
        fresh["available_at"] = datetime.now(timezone.utc).isoformat()
        if not existing.empty:
            kept = existing.loc[~existing.start_date.isin(calendar.start_date)]
            fresh = pd.concat([kept, fresh], ignore_index=True)
        tmp = Path(scratch) / "weekly.csv"
        fresh.to_csv(tmp, index=False)
        tmp.replace(path)
    return {"weeks_added": len(calendar)}
