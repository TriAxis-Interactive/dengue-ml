"""Walk-forward reveal loop tests (ADR 009; cases-only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dengue_ml.forecasting.walk_forward import (
    predict_naive_direct,
    run_cases_only_walk_forward,
)
from dengue_ml.forecasting.zoo import make_naive_predictor, make_ridge_predictor


def _synthetic_panel(
    *,
    n_weeks: int = 80,
    units: tuple[tuple[str, str], ...] = (("Colombo", "COL"), ("Gampaha", "GAM")),
    start: str = "2025-01-06",
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    rows: list[dict[str, object]] = []
    for i in range(n_weeks):
        week_start = start_ts + pd.Timedelta(weeks=i)
        week_end = week_start + pd.Timedelta(days=6)
        iso = week_start.isocalendar()
        for j, (name, code) in enumerate(units):
            rows.append(
                {
                    "year": int(iso.year),
                    "week": int(iso.week),
                    "start_date": week_start,
                    "end_date": week_end,
                    "district": name,
                    "rdhs_code": code,
                    "cases": int(10 + j * 5 + (i % 7)),
                }
            )
    return pd.DataFrame(rows)


def test_predict_naive_direct_persists_level() -> None:
    origin = pd.DataFrame(
        {
            "rdhs_code": ["COL", "GAM"],
            "cases": [10.0, 20.0],
        }
    )
    preds = predict_naive_direct(origin, origin, horizon=4)
    assert len(preds) == 8
    assert set(preds["y_pred"]) == {10.0, 20.0}
    assert set(preds["horizon_step"]) == {1, 2, 3, 4}


def test_walk_forward_naive_scores_and_no_leak(tmp_path: Path) -> None:
    panel = _synthetic_panel(n_weeks=70)
    # Cut: first 60 weeks train-like; last 10 holdout.
    dates = sorted(panel["start_date"].unique())
    cut = dates[59]
    train = panel.loc[panel["start_date"] <= cut].copy()
    holdout = panel.loc[panel["start_date"] > cut].copy()

    centroids = pd.DataFrame(
        {
            "rdhs_code": ["COL", "GAM"],
            "latitude": [6.9, 7.0],
            "longitude": [79.8, 80.0],
        }
    )
    cpath = tmp_path / "centroids.csv"
    centroids.to_csv(cpath, index=False)

    # Override train cut asserts: synthetic years are not 2026w37.
    # Use permissive cut far in the future for this unit test.
    result = run_cases_only_walk_forward(
        train,
        holdout,
        predictors={"naive": make_naive_predictor()},
        horizon=4,
        train_cut_year=2099,
        train_cut_week=53,
        feature_kwargs={"centroids_path": cpath},
    )
    assert not result["forecasts"].empty
    assert not result["scored"].empty
    assert "mae" in result["model_summary"].columns
    assert set(result["model_summary"]["model"]) == {"naive"}
    # Every scored actual belongs to the holdout calendar.
    scored_dates = set(pd.to_datetime(result["scored"]["target_date"]))
    holdout_dates = set(pd.to_datetime(holdout["start_date"]))
    assert scored_dates <= holdout_dates


def test_walk_forward_rejects_train_holdout_overlap() -> None:
    panel = _synthetic_panel(n_weeks=20)
    with pytest.raises(ValueError, match="leaks|must be"):
        run_cases_only_walk_forward(
            panel,
            panel.tail(10),
            predictors={"naive": make_naive_predictor()},
            horizon=2,
            train_cut_year=2099,
            train_cut_week=53,
            build_features=False,
        )


def test_ridge_predictor_smoke(tmp_path: Path) -> None:
    panel = _synthetic_panel(n_weeks=90)
    dates = sorted(panel["start_date"].unique())
    train = panel.loc[panel["start_date"] <= dates[79]].copy()
    holdout = panel.loc[panel["start_date"] > dates[79]].copy()
    cpath = tmp_path / "centroids.csv"
    pd.DataFrame(
        {
            "rdhs_code": ["COL", "GAM"],
            "latitude": [6.9, 7.0],
            "longitude": [79.8, 80.0],
        }
    ).to_csv(cpath, index=False)

    from dengue_ml.data.feature_engineering import build_case_feature_frame
    from dengue_ml.forecasting.train_lgbm import CASE_FEATURE_COLS

    feats = build_case_feature_frame(train, centroids_path=cpath)
    # Drop early rows with NaN lags so ridge can fit.
    feats = feats.dropna(subset=list(CASE_FEATURE_COLS)).copy()
    origin = feats.loc[feats["start_date"] == feats["start_date"].max()].copy()
    pred_fn = make_ridge_predictor()
    out = pred_fn(feats, origin, 4)
    assert len(out) == 2 * 4
    assert out["y_pred"].notna().all()
    assert (out["y_pred"] >= 0).all()
    # Holdout unused here — smoke only.
    assert not holdout.empty
