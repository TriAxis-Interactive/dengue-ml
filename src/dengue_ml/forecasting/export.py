"""Build ForecastBatch payloads for POST /internal/ml/forecasts (ADR 003).

Quality path (project end):
  - Horizon-aware champion: hybrid_h1_naive at week 1; lag-1 naïve at weeks 2/4
  - COVID years excluded from LightGBM training
  - Publish intervals that widen with horizon (honest uncertainty)
  - Version every batch (modelVersion + generatedAt)

Does not claim multi-week ML skill or pandemic foresight.
"""

from __future__ import annotations

import argparse
import json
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
    "KLM": "AMP",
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

RISK_RANK = {"low": 0, "moderate": 1, "high": 2, "very_high": 3}


def _risk_rank(risk_level: object) -> int:
    """Return severity rank; raise if riskLevel is not a known OpenAPI value."""
    key = str(risk_level)
    if key not in RISK_RANK:
        raise ValueError(
            f"invalid riskLevel={risk_level!r}; expected one of {sorted(RISK_RANK)}"
        )
    return RISK_RANK[key]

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
        if predicted < 10:
            return "low"
        if predicted < 40:
            return "moderate"
        if predicted < 100:
            return "high"
        return "very_high"
    p50, p75, p90 = np.percentile(y[-104:], [50, 75, 90])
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
    residual_quantile: float = 0.8,
) -> tuple[float, float]:
    """
    Horizon-aware interval from recent week-to-week residual quantiles.

    Uses the ``residual_quantile`` of |Δy| (default q80) instead of MAD so
    bands cover typical shocks; longer horizons widen by √h. h≥2 also gets a
    trust penalty because those points are persistence-only, not ML.
    """
    if not 0.5 <= residual_quantile < 1.0:
        raise ValueError("residual_quantile must be in [0.5, 1)")
    y = np.asarray(pd.to_numeric(history_cases, errors="coerce"), dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 8:
        scale = max(float(predicted) * 0.35, 1.0)
    else:
        diffs = np.abs(np.diff(y[-52:]))
        if len(diffs):
            scale = float(np.quantile(diffs, residual_quantile))
        else:
            scale = max(float(predicted) * 0.35, 1.0)
        scale = max(scale, 1.0)
    # h>=2 is persistence-only in this export → inflate uncertainty.
    trust_penalty = 1.0 if horizon_week == 1 else 1.35
    width = scale * float(np.sqrt(horizon_week)) * trust_penalty
    low = max(0.0, float(predicted) - width)
    high = float(predicted) + width
    return low, high


def _round_nonneg(value: float, ndigits: int = 2) -> float:
    return float(round(max(0.0, float(value)), ndigits))


def _latest_panel_origin(
    panel: pd.DataFrame,
    *,
    horizon: int,
    group_col: str = "rdhs_code",
) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    """Train through latest complete origin; origin_rows = last observed week.

    ``horizon`` is required (max forecast week step) and must be passed
    explicitly so callers cannot omit the history-length check by accident.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    panel = panel.sort_values([group_col, "start_date"], kind="mergesort").reset_index(
        drop=True
    )
    dates = pd.Index(sorted(panel["start_date"].dropna().unique()))
    if len(dates) < horizon + 2:
        raise ValueError(
            f"Not enough calendar weeks to build an origin forecast "
            f"(need >= {horizon + 2} distinct weeks, got {len(dates)})"
        )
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

    Week 1: hybrid_h1_naive (COVID-excluded LGBM blend).
    Weeks 2+: lag-1 naïve from the last *observed* level (not ML).
    """
    weeks = sorted({int(h) for h in horizon_weeks})
    if not weeks or min(weeks) < 1:
        raise ValueError("horizon_weeks must be positive integers")
    max_h = max(weeks)

    panel = build_case_weather_feature_frame(cases, weather)
    panel = add_baseline_forecasts(panel, group_col=group_col, value_col=value_col)
    cutoff, train, origin_rows = _latest_panel_origin(
        panel, horizon=max_h, group_col=group_col
    )

    models_h = fit_direct_horizon_models(
        train,
        horizon=max(max_h, 1),
        group_col=group_col,
        value_col=value_col,
        feature_cols=CASE_WEATHER_FEATURE_COLS,
        interruption_mode="exclude",
    )
    pred_h1 = predict_direct_horizon_cases(
        models_h,
        origin_rows,
        horizon=1,
        value_col=value_col,
        blend_with_naive=hybrid_h1_blend,
        feature_cols=CASE_WEATHER_FEATURE_COLS,
    )
    h1_map = {
        rec.rdhs_code: float(rec.pred_lightgbm)
        for rec in pred_h1.itertuples(index=False)
        if int(rec.horizon_step) == 1
    }

    last_level = origin_rows.set_index(group_col)[value_col].astype(float).to_dict()
    if "district" in origin_rows.columns:
        district_map = (
            origin_rows.drop_duplicates(group_col)
            .set_index(group_col)["district"]
            .astype(str)
            .to_dict()
        )
    else:
        # Optional display field; processed panels include it, but callers may omit it.
        district_map = {
            code: "" for code in origin_rows[group_col].drop_duplicates().tolist()
        }

    rows: list[dict[str, Any]] = []
    for unit, g in train.groupby(group_col, sort=True):
        history = g.sort_values("start_date", kind="mergesort")[value_col]
        last = float(last_level.get(unit, history.iloc[-1]))
        h1 = float(h1_map.get(unit, last))
        for w in weeks:
            # Horizon-aware: ML only at week 1; naïve persistence thereafter.
            pred = h1 if w == 1 else last
            method = "hybrid_h1" if w == 1 else "naive_lag1"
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
                    "forecast_method": method,
                    "risk_level": risk,
                    "confidence_low": lo,
                    "confidence_high": hi,
                }
            )
    return pd.DataFrame(rows)


def _combine_interval_bounds(
    preds: list[float],
    lows: list[float],
    highs: list[float],
) -> tuple[float, float, float]:
    """
    Sum point forecasts; combine interval half-widths in quadrature.

    Summing confidenceLow/High directly understates uncertainty. For roughly
    independent RDHS components, use sqrt(sum(width^2)) on each side.
    """
    pred = float(sum(preds))
    if len(preds) == 1:
        return pred, float(lows[0]), float(highs[0])
    left = [
        max(0.0, float(p) - float(lo)) for p, lo in zip(preds, lows, strict=True)
    ]
    right = [
        max(0.0, float(hi) - float(p)) for p, hi in zip(preds, highs, strict=True)
    ]
    half_lo = float(np.sqrt(sum(w * w for w in left)))
    half_hi = float(np.sqrt(sum(w * w for w in right)))
    return pred, max(0.0, pred - half_lo), pred + half_hi


def _aggregate_district_items(
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One Forecast per districtCode × horizonDays (sum AMP+KLM into AMP)."""
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for item in items:
        key = (str(item["districtCode"]), int(item["horizonDays"]))
        buckets.setdefault(key, []).append(item)

    out: list[dict[str, Any]] = []
    for (district_code, horizon_days), group in sorted(buckets.items()):
        preds = [float(g["predictedIncidence"]) for g in group]
        lows = [float(g["confidenceLow"]) for g in group]
        highs = [float(g["confidenceHigh"]) for g in group]
        pred, lo, hi = _combine_interval_bounds(preds, lows, highs)
        # Fail loud on unknown levels (do not treat them as rank 0 / low).
        risk = max(group, key=lambda g: _risk_rank(g["riskLevel"]))["riskLevel"]
        base = group[0]
        out.append(
            {
                "districtCode": district_code,
                "horizonDays": horizon_days,
                "riskLevel": risk,
                "predictedIncidence": _round_nonneg(pred),
                "predictedDeaths": None,
                "confidenceLow": _round_nonneg(lo),
                "confidenceHigh": _round_nonneg(hi),
                "modelVersion": base["modelVersion"],
                "generatedAt": base["generatedAt"],
            }
        )
    return out


def points_to_forecast_batch(
    points: pd.DataFrame,
    *,
    model_version: str = DEFAULT_MODEL_VERSION,
    generated_at: datetime | None = None,
    aggregate_districts: bool = True,
) -> dict[str, Any]:
    """Convert point table to OpenAPI ForecastBatch (districtCode = 25-list)."""
    if generated_at is None:
        generated_at = datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        generated_at = generated_at.replace(tzinfo=timezone.utc)
    generated = generated_at.isoformat().replace("+00:00", "Z")

    items: list[dict[str, Any]] = []
    for rec in points.itertuples(index=False):
        rdhs = str(rec.rdhs_code)
        district_code = RDHS_TO_DISTRICT_CODE.get(rdhs)
        if district_code is None:
            raise ValueError(f"No DistrictCode mapping for rdhs_code={rdhs!r}")
        items.append(
            {
                "districtCode": district_code,
                "horizonDays": int(rec.horizon_days),
                "riskLevel": str(rec.risk_level),
                "predictedIncidence": _round_nonneg(float(rec.predicted_incidence)),
                "predictedDeaths": None,
                "confidenceLow": _round_nonneg(float(rec.confidence_low)),
                "confidenceHigh": _round_nonneg(float(rec.confidence_high)),
                "modelVersion": model_version,
                "generatedAt": generated,
            }
        )
    if aggregate_districts:
        items = _aggregate_district_items(items)
    return {
        "modelVersion": model_version,
        "generatedAt": generated,
        "items": items,
    }


def validate_forecast_batch(batch: dict[str, Any]) -> list[str]:
    """Lightweight structural checks against OpenAPI ForecastBatch / Forecast."""
    errors: list[str] = []
    for key in ("modelVersion", "generatedAt", "items"):
        if key not in batch:
            errors.append(f"missing top-level key: {key}")
    items = batch.get("items")
    if not isinstance(items, list) or len(items) < 1:
        errors.append("items must be a non-empty list")
        return errors

    required = (
        "districtCode",
        "horizonDays",
        "riskLevel",
        "predictedIncidence",
        "modelVersion",
        "generatedAt",
    )
    seen: set[tuple[str, int]] = set()
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append(f"items[{i}] is not an object")
            continue
        for key in required:
            if key not in item:
                errors.append(f"items[{i}] missing {key}")
        if item.get("riskLevel") not in RISK_RANK:
            errors.append(f"items[{i}] invalid riskLevel={item.get('riskLevel')!r}")
        try:
            h = int(item.get("horizonDays"))
            if h < 1:
                errors.append(f"items[{i}] horizonDays must be >= 1")
        except (TypeError, ValueError):
            errors.append(f"items[{i}] horizonDays must be int")
            continue
        code = str(item.get("districtCode", ""))
        key = (code, h)
        if key in seen:
            errors.append(f"duplicate districtCode+horizonDays: {key}")
        seen.add(key)
        try:
            if float(item.get("predictedIncidence")) < 0:
                errors.append(f"items[{i}] predictedIncidence < 0")
        except (TypeError, ValueError):
            errors.append(f"items[{i}] predictedIncidence not numeric")
    return errors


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
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export hybrid_h1_naive ForecastBatch for POST /internal/ml/forecasts"
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("data/processed/weekly_cases_clean.csv"),
    )
    parser.add_argument(
        "--weather",
        type=Path,
        default=Path("data/processed/weekly_weather.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/sample/forecast_batch_sample.json"),
    )
    parser.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    args = parser.parse_args(argv)

    batch = build_forecast_batch_from_processed(
        args.cases,
        args.weather,
        model_version=args.model_version,
    )
    errs = validate_forecast_batch(batch)
    if errs:
        raise SystemExit("ForecastBatch validation failed:\n- " + "\n- ".join(errs))
    path = write_forecast_batch(batch, args.out)
    print(
        f"wrote {path} items={len(batch['items'])} "
        f"modelVersion={batch['modelVersion']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
