"""NASA POWER daily point client for Sri Lanka RDHS weather ingest."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import httpx
import pandas as pd

POWER_DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
DEFAULT_PARAMETERS = ("PRECTOTCORR", "T2M", "RH2M")
DEFAULT_COMMUNITY = "AG"
FILL_VALUE = -999.0


def load_rdhs_centroids(path: str | Path) -> pd.DataFrame:
    """Load RDHS HQ / representative point coordinates."""
    frame = pd.read_csv(path)
    required = {"rdhs_code", "latitude", "longitude"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing centroid columns: {missing}")
    if frame["rdhs_code"].duplicated().any():
        raise ValueError("Duplicate rdhs_code in centroids file")
    return frame.sort_values("rdhs_code", kind="mergesort").reset_index(drop=True)


def _yyyymmdd(value: pd.Timestamp | str) -> str:
    ts = pd.Timestamp(value)
    return f"{ts.year:04d}{ts.month:02d}{ts.day:02d}"


def _parse_power_payload(payload: dict) -> pd.DataFrame:
    """Convert POWER JSON feature payload to a tidy daily frame."""
    props = payload.get("properties", {}).get("parameter", {})
    if not props:
        raise ValueError("NASA POWER response missing properties.parameter")

    series_by_param: dict[str, pd.Series] = {}
    for param, values in props.items():
        s = pd.Series(values, dtype="float64")
        s.index = pd.to_datetime(s.index.astype(str), format="%Y%m%d")
        s = s.mask(s <= FILL_VALUE + 1e-9)
        series_by_param[param] = s

    frame = pd.DataFrame(series_by_param).sort_index()
    frame.index.name = "date"
    return frame.reset_index()


def fetch_power_daily_point(
    *,
    latitude: float,
    longitude: float,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    parameters: Iterable[str] = DEFAULT_PARAMETERS,
    community: str = DEFAULT_COMMUNITY,
    timeout_s: float = 120.0,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """
    Fetch daily NASA POWER meteorology for one lat/lon point.

    Parameters (AG community defaults):
      - PRECTOTCORR: precipitation corrected (mm/day)
      - T2M: temperature at 2m (C)
      - RH2M: relative humidity at 2m (%)
    """
    params = {
        "parameters": ",".join(parameters),
        "community": community,
        "longitude": f"{float(longitude):.4f}",
        "latitude": f"{float(latitude):.4f}",
        "start": _yyyymmdd(start),
        "end": _yyyymmdd(end),
        "format": "JSON",
    }
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        response = http.get(POWER_DAILY_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            http.close()
    return _parse_power_payload(payload)


def _year_chunks(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    years_per_chunk: int = 5,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    chunks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cursor = pd.Timestamp(start).normalize()
    stop = pd.Timestamp(end).normalize()
    while cursor <= stop:
        chunk_end = min(
            cursor + pd.DateOffset(years=years_per_chunk) - pd.Timedelta(days=1),
            stop,
        )
        chunks.append((cursor, pd.Timestamp(chunk_end)))
        cursor = pd.Timestamp(chunk_end) + pd.Timedelta(days=1)
    return chunks


def fetch_power_daily_cached(
    *,
    rdhs_code: str,
    latitude: float,
    longitude: float,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    cache_dir: str | Path,
    parameters: Iterable[str] = DEFAULT_PARAMETERS,
    community: str = DEFAULT_COMMUNITY,
    years_per_chunk: int = 5,
    pause_s: float = 0.4,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """
    Fetch (or load cached) daily POWER series for one RDHS point.

    Cache layout: ``{cache_dir}/{rdhs_code}_{start}_{end}.csv`` per year-chunk.
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    parts: list[pd.DataFrame] = []

    owns_client = client is None
    http = client or httpx.Client(timeout=120.0)
    try:
        for chunk_start, chunk_end in _year_chunks(
            start_ts, end_ts, years_per_chunk=years_per_chunk
        ):
            cache_path = (
                cache_root
                / f"{rdhs_code}_{_yyyymmdd(chunk_start)}_{_yyyymmdd(chunk_end)}.csv"
            )
            if cache_path.exists():
                chunk = pd.read_csv(cache_path, parse_dates=["date"])
            else:
                chunk = fetch_power_daily_point(
                    latitude=latitude,
                    longitude=longitude,
                    start=chunk_start,
                    end=chunk_end,
                    parameters=parameters,
                    community=community,
                    client=http,
                )
                chunk.to_csv(cache_path, index=False)
                meta_path = cache_path.with_suffix(".json")
                meta_path.write_text(
                    json.dumps(
                        {
                            "rdhs_code": rdhs_code,
                            "latitude": latitude,
                            "longitude": longitude,
                            "start": _yyyymmdd(chunk_start),
                            "end": _yyyymmdd(chunk_end),
                            "parameters": list(parameters),
                            "community": community,
                            "source": POWER_DAILY_URL,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                time.sleep(pause_s)
            parts.append(chunk)
    finally:
        if owns_client:
            http.close()

    daily = pd.concat(parts, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.drop_duplicates(subset=["date"], keep="last").sort_values(
        "date", kind="mergesort"
    )
    daily.insert(0, "rdhs_code", rdhs_code)
    daily.insert(1, "latitude", float(latitude))
    daily.insert(2, "longitude", float(longitude))
    return daily.reset_index(drop=True)
