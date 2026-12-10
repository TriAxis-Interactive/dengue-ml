"""Build ForecastBatch payloads for POST /internal/ml/forecasts (ADR 003).

Uses the Module 2+ champion path: hybrid_h1_naive with COVID-year exclusion
in LightGBM training (h=1 ML blend, lag-1 naïve for h>=2).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from dengue_ml.data.feature_engineering import (
    build_case_weather_feature_frame,
    load_processed_weekly_cases,
    load_processed_weekly_weather,
)
from dengue_ml.forecasting.baselines import add_baseline_forecasts
from dengue_ml.forecasting.train_lgbm import (
    CASE_WEATHER_FEATURE_COLS,
    fit_direct_horizon_models,
    predict_direct_horizon_cases,
)

# Product API uses 25 DistrictCode values; Kalmunai (KLM) is RDHS-only → Ampara.
RDHS_TO_DISTRICT_CODE: dict[str, str] = {
    "COL": "COL",
    "GAM": "GAM",
    "KAL": "KAL",
    "KAN": "KAN",
    "MAT": "MAT",
    "NUE": "NUE",
    "GAL": "GAL",
    "MTR": "MTR",
    "HAM": "HAM",
    "JAF": "JAF",
    "KIL": "KIL",
    "MAN": "MAN",
    "VAV": "VAV",
    "MUL": "MUL",
    "BAT": "BAT",
    "AMP": "AMP",
    "KLM": "AMP",  # Kalmunai → Ampara for DistrictCode contract
    "TRI": "TRI",
    "KUR": "KUR",
    "PUT": "PUT",
    "ANU": "ANU",
    "POL": "POL",
    "BAD": "BAD",
    "MON": "MON",
    "RAT": "RAT",
    "KEG": "KEG",
}

# Week steps published to the API (ADR 003: 1/2/4 weeks).
DEFAULT_HORIZON_WEEKS: tuple[int, ...] = (1, 2, 4)
DEFAULT_MODEL_VERSION = "forecast-hybrid-h1-covidexcl-2026.12.10"
DEFAULT_HYBRID_H1_BLEND = 0.7


def horizon_weeks_to_days(weeks: int) -> int:
    if weeks < 1:
        raise ValueError("weeks must be >= 1")
    return int(weeks) * 7


def risk_level_from_history(
    predicted: float,
    history_cases: pd.Series | np.ndarray,
    *,
    min_history: int = 26,
) -> str:
    """Map predicted incidence to RiskLevel using unit trailing percentiles."""
    y = np.asarray(pd.to_numeric(history_cases, errors="coerce"), dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < min_history:
        # Sparse history: absolute heuristic on weekly counts.
        if predicted < 10:
            return "low"
        if predicted < 40:
            return "moderate"
        if predicted < 100:
            return "high"
        return "very_high"
    p50, p75, p90 = np.percentile(y, [50, 75, 90])
    if predicted <= p50:
        return "low"
    if predicted <= p75:
        return "moderate"
    if predicted <= p90:
        return "high"
    return "very_high"


def simple_confidence_band(
    predicted: float,
    history_cases: pd.Series | np.ndarray,
    *,
    horizon_week: int,
) -> tuple[float, float]:
    """Wide, honest band from recent week-to-week MAD scaled by horizon."""
    y = np.asarray(pd.to_numeric(history_cases, errors="coerce"), dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 8:
        scale = max(predicted * 0.35, 1.0)
    else:
        diffs = np.abs(np.diff(y[-52:]))
        scale = float(np.median(diffs)) if len(diffs) else max(predicted * 0.35, 1.0)
        scale = max(scale, 1.0)
    width = scale * float(np.sqrt(horizon_week))
    low = max(0.0, float(predicted) - width)
    high = float(predicted) + width
    return low, high


def _latest_panel_origin(
    panel: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
    horizon: int,
) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    """Train through latest complete origin; origin_rows = last observed week."""
    panel = panel.sort_values([group_col, "start_date"], kind="mergesort").reset_index(
        drop=True
    )
    dates = pd.Index(sorted(panel["start_date"].dropna().unique()))
    if len(dates) < horizon + 2:
        raise ValueError("Not enough calendar weeks to build an origin forecast")
    # Use the latest observed week as origin (predict the next horizons ahead).
    cutoff = pd.Timestamp(dates[-1])
    train = panel.loc[panel["start_date"] <= cutoff].copy()
    origin_rows = panel.loc[panel["start_date"] == cutoff].copy()
    if origin_rows.empty:
        raise ValueError("No origin rows at latest date")
    return cutoff, train, origin_rows


def build_hybrid_point_forecasts(
    cases: pd.DataFrame,
    weather: pd.DataFrame,
    *,
    horizon_weeks: Iterable[int] = DEFAULT_HORIZON_WEEKS,
    hybrid_h1_blend: float = DEFAULT_HYBRID_H1_BLEND,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
) -> pd.DataFrame:
    """
    One row per rdhs_code × horizon_week at the latest origin.

    Columns: rdhs_code, district, origin_end_date, horizon_week, horizon_days,
    predicted_incidence, risk_level, confidence_low, confidence_high.
    """
    weeks = sorted({int(h) for h in horizon_weeks})
    if not weeks or min(weeks) < 1:
        raise ValueError("horizon_weeks must be positive integers")
    max_h = max(weeks)

    panel = build_case_weather_feature_frame(cases, weather)
    panel = add_baseline_forecasts(panel, group_col=group_col, value_col=value_col)
    cutoff, train, origin_rows = _latest_panel_origin(panel, horizon=max_h)

    models_h = fit_direct_horizon_models(
        train,
        horizon=max_h,
        group_col=group_col,
        value_col=value_col,
        feature_cols=CASE_WEATHER_FEATURE_COLS,
        interruption_mode="exclude",
    )
    pred_h1 = predict_direct_horizon_cases(
        models_h,
        origin_rows,
        horizon=max(max_h, 1),
        value_col=value_col,
        blend_with_naive=hybrid_h1_blend,
        feature_cols=CASE_WEATHER_FEATURE_COLS,
    )
    h1_map = {
        rec.rdhs_code: float(rec.pred_lightgbm)
        for rec in pred_h1.itertuples(index=False)
        if int(rec.horizon_step) == 1
    }

    # Multi-step naïve chain from last observed level (same as hybrid h>=2).
    last_level = origin_rows.set_index(group_col)[value_col].astype(float).to_dict()
    district_map = (
        origin_rows.drop_duplicates(group_col)
        .set_index(group_col)["district"]
        .astype(str)
        .to_dict()
    )

    rows: list[dict[str, Any]] = []
    for unit, g in train.groupby(group_col, sort=True):
        history = g.sort_values("start_date", kind="mergesort")[value_col]
        last = float(last_level.get(unit, history.iloc[-1]))
        # Live edge: h=1 = hybrid; h>=2 = persist that h=1 level (recursive
        # lag-1). Rolling-origin backtests can use realized mid-horizon actuals;
        # a pure origin export cannot.
        h1 = float(h1_map.get(unit, last))
        for w in weeks:
            pred = h1
            risk = risk_level_from_history(pred, history)
            lo, hi = simple_confidence_band(pred, history, horizon_week=w)
            rows.append(
                {
                    "rdhs_code": unit,
                    "district": district_map.get(unit, ""),
                    "origin_end_date": cutoff,
                    "horizon_week": w,
                    "horizon_days": horizon_weeks_to_days(w),
                    "predicted_incidence": pred,
                    "risk_level": risk,
                    "confidence_low": lo,
                    "confidence_high": hi,
                }
            )
    return pd.DataFrame(rows)


def points_to_forecast_batch(
    points: pd.DataFrame,
    *,
    model_version: str = DEFAULT_MODEL_VERSION,
    generated_at: datetime | None = None,
    include_kalmunai_as_ampara: bool = True,
) -> dict[str, Any]:
    """Convert point table to OpenAPI ForecastBatch (districtCode = 25-list)."""
    if generated_at is None:
        generated_at = datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=timezone.utc)

    items: list[dict[str, Any]] = []
    for rec in points.itertuples(index=False):
        rdhs = str(rec.rdhs_code)
        if rdhs == "KLM" and not include_kalmunai_as_ampara:
            continue
        district_code = RDHS_TO_DISTRICT_CODE.get(rdhs)
        if district_code is None:
            raise ValueError(f"No DistrictCode mapping for rdhs_code={rdhs!r}")
        items.append(
            {
                "districtCode": district_code,
                "horizonDays": int(rec.horizon_days),
                "riskLevel": str(rec.risk_level),
                "predictedIncidence": float(rec.predicted_incidence),
                "predictedDeaths": None,
                "confidenceLow": float(rec.confidence_low),
                "confidenceHigh": float(rec.confidence_high),
                "modelVersion": model_version,
                "generatedAt": generated_at.isoformat().replace("+00:00", "Z"),
            }
        )
    # If KLM and AMP both map to AMP, keep both rows (same districtCode) —
    # backend may upsert by district+horizon; document dual contribution.
    return {
        "modelVersion": model_version,
        "generatedAt": generated_at.isoformat().replace("+00:00", "Z"),
        "items": items,
    }


def build_forecast_batch_from_processed(
    cases_path: str | Path,
    weather_path: str | Path,
    *,
    model_version: str = DEFAULT_MODEL_VERSION,
    horizon_weeks: Iterable[int] = DEFAULT_HORIZON_WEEKS,
    hybrid_h1_blend: float = DEFAULT_HYBRID_H1_BLEND,
) -> dict[str, Any]:
    """Load processed CSVs and build a ForecastBatch dict."""
    cases = load_processed_weekly_cases(cases_path)
    weather = load_processed_weekly_weather(weather_path)
    points = build_hybrid_point_forecasts(
        cases,
        weather,
        horizon_weeks=horizon_weeks,
        hybrid_h1_blend=hybrid_h1_blend,
    )
    return points_to_forecast_batch(points, model_version=model_version)


def write_forecast_batch(
    batch: dict[str, Any],
    path: str | Path,
) -> Path:
    """Write ForecastBatch JSON (UTF-8)."""
    import json

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
    return out
