"""Cases-only walk-forward reveal loop (ADR 009 / 010).

Train history starts at ≤2026w37. Holdout weeks are revealed one at a time.
Predictions are direct multi-horizon (h=1..H); no recursive rollout.
Weather covariates are intentionally excluded in this phase.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from dengue_ml.data.actuals_source import (
    TRAIN_CUT_WEEK,
    TRAIN_CUT_YEAR,
    assert_at_most_epi_week,
    assert_no_holdout_leakage,
)
from dengue_ml.data.feature_engineering import build_case_feature_frame
from dengue_ml.utils.metrics import walk_forward_metric_suite

Predictor = Callable[
    [pd.DataFrame, pd.DataFrame, int],
    pd.DataFrame,
]
"""(feature_panel_history, origin_rows, horizon) -> long preds.

Returned columns: rdhs_code, horizon_step, y_pred, model
"""


def _sorted_calendar(frames: Sequence[pd.DataFrame]) -> list[pd.Timestamp]:
    dates = pd.concat([f["start_date"] for f in frames if not f.empty], ignore_index=True)
    return [pd.Timestamp(d) for d in sorted(dates.dropna().unique())]


def _date_index(calendar: Sequence[pd.Timestamp]) -> dict[pd.Timestamp, int]:
    return {pd.Timestamp(d): i for i, d in enumerate(calendar)}


def predict_naive_direct(
    feature_panel: pd.DataFrame,
    origin_rows: pd.DataFrame,
    horizon: int,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    model_name: str = "naive",
) -> pd.DataFrame:
    """Direct multi-horizon persistence: ŷ_{t+h} = y_t for all h (ADR bar)."""
    del feature_panel  # naïve only needs origin levels
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    rows: list[dict[str, object]] = []
    for rec in origin_rows.itertuples(index=False):
        level = float(getattr(rec, value_col))
        code = str(getattr(rec, group_col))
        for h in range(1, horizon + 1):
            rows.append(
                {
                    "rdhs_code": code,
                    "horizon_step": h,
                    "y_pred": level,
                    "model": model_name,
                }
            )
    return pd.DataFrame(rows)


def run_cases_only_walk_forward(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    predictors: dict[str, Predictor] | None = None,
    horizon: int = 4,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    train_cut_year: int = TRAIN_CUT_YEAR,
    train_cut_week: int = TRAIN_CUT_WEEK,
    build_features: bool = True,
    feature_kwargs: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Reveal holdout weeks one-by-one; score direct h=1..H forecasts as targets arrive.

    Returns:
      - ``forecasts``: every issued prediction (with target_date, origin_date)
      - ``scored``: rows where actuals were revealed (y_true, y_pred, metrics keys later)
      - ``origin_summary``: per origin × model metric suite on newly revealed points
      - ``model_summary``: pooled metric suite per model over all scored rows
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if holdout.empty:
        raise ValueError("holdout panel is empty")

    assert_at_most_epi_week(
        train, train_cut_year, train_cut_week, label="walk-forward train"
    )
    assert_no_holdout_leakage(
        train,
        holdout,
        train_cut_year=train_cut_year,
        train_cut_week=train_cut_week,
    )

    pred_map: dict[str, Predictor] = dict(predictors or {})
    if not pred_map:
        pred_map["naive"] = (
            lambda panel, origin, h: predict_naive_direct(
                panel, origin, h, group_col=group_col, value_col=value_col
            )
        )

    available = (
        train.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    holdout_sorted = (
        holdout.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    calendar = _sorted_calendar([available, holdout_sorted])
    cal_index = _date_index(calendar)
    reveal_dates = [pd.Timestamp(d) for d in sorted(holdout_sorted["start_date"].unique())]

    feat_kwargs = dict(feature_kwargs or {})
    pending: list[dict[str, object]] = []
    forecast_rows: list[dict[str, object]] = []
    scored_rows: list[dict[str, object]] = []
    origin_summaries: list[dict[str, object]] = []

    for reveal_date in reveal_dates:
        origin_date = pd.Timestamp(available["start_date"].max())
        origin_i = cal_index[origin_date]
        if origin_i + 1 >= len(calendar):
            break

        if build_features:
            panel_feat = build_case_feature_frame(available, **feat_kwargs)
        else:
            panel_feat = available

        origin_rows = panel_feat.loc[
            panel_feat["start_date"] == origin_date
        ].copy()
        if origin_rows.empty:
            raise ValueError(f"No origin rows at {origin_date.date()}")

        for model_name, predict_fn in pred_map.items():
            preds = predict_fn(panel_feat, origin_rows, horizon)
            required = {"rdhs_code", "horizon_step", "y_pred"}
            missing = required - set(preds.columns)
            if missing:
                raise ValueError(f"{model_name} predictions missing columns: {missing}")
            if "model" not in preds.columns:
                preds = preds.assign(model=model_name)
            for rec in preds.itertuples(index=False):
                h = int(rec.horizon_step)
                target_i = origin_i + h
                if target_i >= len(calendar):
                    continue
                target_date = calendar[target_i]
                row = {
                    "model": str(rec.model),
                    "rdhs_code": str(rec.rdhs_code),
                    "horizon_step": h,
                    "y_pred": float(rec.y_pred),
                    "origin_date": origin_date,
                    "target_date": target_date,
                    "origin_year": int(
                        origin_rows["year"].iloc[0]
                        if "year" in origin_rows.columns
                        else origin_date.isocalendar().year
                    ),
                    "origin_week": int(
                        origin_rows["week"].iloc[0]
                        if "week" in origin_rows.columns
                        else origin_date.isocalendar().week
                    ),
                }
                forecast_rows.append(row)
                pending.append(row)

        # Reveal this week's actuals into history.
        week_actuals = holdout_sorted.loc[
            holdout_sorted["start_date"] == reveal_date
        ].copy()
        if week_actuals.empty:
            continue
        available = (
            pd.concat([available, week_actuals], ignore_index=True)
            .sort_values([group_col, "start_date"], kind="mergesort")
            .reset_index(drop=True)
        )

        actual_map = {
            str(r.rdhs_code): float(getattr(r, value_col))
            for r in week_actuals.itertuples(index=False)
        }

        newly_scored: list[dict[str, object]] = []
        still_pending: list[dict[str, object]] = []
        for item in pending:
            if pd.Timestamp(item["target_date"]) != reveal_date:
                still_pending.append(item)
                continue
            code = str(item["rdhs_code"])
            if code not in actual_map:
                still_pending.append(item)
                continue
            scored = {
                **item,
                "y_true": actual_map[code],
                "reveal_date": reveal_date,
            }
            newly_scored.append(scored)
            scored_rows.append(scored)
        pending = still_pending

        if newly_scored:
            by_model: dict[str, list[dict[str, object]]] = {}
            for row in newly_scored:
                by_model.setdefault(str(row["model"]), []).append(row)
            for model_name, rows in by_model.items():
                y_true = [float(r["y_true"]) for r in rows]
                y_pred = [float(r["y_pred"]) for r in rows]
                suite = walk_forward_metric_suite(y_true, y_pred)
                origin_summaries.append(
                    {
                        "origin_date": origin_date,
                        "reveal_date": reveal_date,
                        "model": model_name,
                        "n_scored": len(rows),
                        **suite,
                    }
                )

    forecasts = pd.DataFrame(forecast_rows)
    scored = pd.DataFrame(scored_rows)
    origin_summary = pd.DataFrame(origin_summaries)

    model_summary_rows: list[dict[str, object]] = []
    if not scored.empty:
        for model_name, grp in scored.groupby("model", sort=True):
            suite = walk_forward_metric_suite(grp["y_true"], grp["y_pred"])
            model_summary_rows.append(
                {"model": model_name, "n_scored": int(len(grp)), **suite}
            )
    model_summary = pd.DataFrame(model_summary_rows)

    return {
        "forecasts": forecasts,
        "scored": scored,
        "origin_summary": origin_summary,
        "model_summary": model_summary,
    }


def default_cases_only_predictors(
    *,
    include_lightgbm: bool = True,
    lgbm_overrides: dict[str, Any] | None = None,
) -> dict[str, Predictor]:
    """Naïve bar plus optional cases-only LightGBM (no weather)."""
    from dengue_ml.forecasting.zoo import make_lightgbm_predictor, make_naive_predictor

    out: dict[str, Predictor] = {"naive": make_naive_predictor()}
    if include_lightgbm:
        out["lightgbm"] = make_lightgbm_predictor(**(lgbm_overrides or {}))
    return out
