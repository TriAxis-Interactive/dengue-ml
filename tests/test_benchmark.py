"""Regression tests for frozen mixed-source development and deadline replays."""

import pickle

import numpy as np
import pandas as pd
import pytest

from dengue_ml.data.feature_engineering import load_rdhs_centroids
from dengue_ml.forecasting import train_lgbm, walk_forward, zoo


def panel(n=16, codes=("COL", "GAM"), source="wer"):
    dates = pd.date_range(end="2026-12-07", periods=n, freq="7D")
    rows = pd.MultiIndex.from_product([dates, codes], names=["start_date", "rdhs_code"])
    f = rows.to_frame(index=False)
    return f.assign(
        year=f.start_date.dt.isocalendar().year, week=f.start_date.dt.isocalendar().week,
        district=f.rdhs_code, end_date=f.start_date + pd.Timedelta(days=6),
        cases=np.arange(len(f)) + 1, source=source,
        available_at=(f.start_date + pd.Timedelta(days=7)).dt.tz_localize("Asia/Colombo"),
    )


def test_full_window_paired_counts_and_weekly_variability():
    from dengue_ml.forecasting.benchmark import run_benchmark

    data = panel(codes=load_rdhs_centroids().rdhs_code)
    holdout = data.iloc[78:].assign(source="ndcu")
    result = run_benchmark(data.iloc[:78], holdout, members=("naive",))
    summary = result["primary"].iloc[0]
    assert summary.n_scored == 338 and summary.n_weeks == 13
    assert summary.mae == 26 and summary.weekly_mae_sd == 0
    assert len(result["scored"]) == 1196
    assert len(result["origin_summary"]) == 46
    assert not summary.winner


def test_replay_freezes_once_and_preserves_missing_calendar_week(monkeypatch):
    data = panel()
    fits = []
    fit = zoo.fit_cases_model

    def tracked(name, frame, horizon, **kw):
        fits.append(frame.start_date.max())
        return fit(name, frame, horizon, **kw)

    monkeypatch.setattr(zoo, "fit_cases_model", tracked)
    result = walk_forward.run_cases_only_walk_forward(
        data.iloc[:6], data.iloc[8:], predictors={"naive": zoo.make_naive_predictor()},
        build_features=False,
    )
    assert fits == [pd.Timestamp("2026-09-07")]
    first = result["scored"].query("horizon_step == 1").iloc[0]
    assert first.target_date == pd.Timestamp("2026-09-21")
    assert first.direct_lead == 2 and first.y_pred == 5
    assert len(result["pending"]) == 2


def test_deadline_freezes_before_late_reports_and_respects_revisions():
    data = panel()
    rev = data.iloc[4:6].assign(cases=999, available_at="2026-09-21T00:00:00+05:30")
    train = pd.concat([data.iloc[:6], rev], ignore_index=True)
    result = walk_forward.run_cases_only_walk_forward(
        train, data.iloc[6:], deadline=True, build_features=False,
    )
    rows = result["scored"].query("rdhs_code == 'COL' and horizon_step == 1")
    assert rows.y_pred.tolist()[:2] == [3, 5]
    assert rows.direct_lead.tolist()[:2] == [2, 2]
    assert rows.fit_cutoff.unique().tolist() == [pd.Timestamp("2026-08-31")]
    assert str(rows.iloc[0].issued_at) == "2026-09-13 23:00:00+05:30"
    changed = data.iloc[6:].assign(cases=500)
    second = walk_forward.run_cases_only_walk_forward(
        train, changed, deadline=True, build_features=False,
    )["scored"].query("rdhs_code == 'COL' and horizon_step == 1")
    assert second.y_pred.tolist()[:3] == [3, 5, 500]


def test_unsupported_lead_is_explicit_persistence():
    data = panel()
    late = data.iloc[6:].assign(available_at="2027-01-01T00:00:00Z")
    out = walk_forward.run_cases_only_walk_forward(
        data.iloc[:6], late, deadline=True, build_features=False,
    )["forecasts"]
    stale = out.query("direct_lead > 8")
    assert set(stale.y_pred) == {5, 6}
    assert stale.fallback.eq("unsupported_lead").all()


def test_source_guard_and_incomplete_coverage():
    from dengue_ml.forecasting.benchmark import run_benchmark

    data = panel(codes=load_rdhs_centroids().rdhs_code)
    holdout = data.iloc[78:].assign(source="ndcu")
    with pytest.raises(ValueError, match="local training panel"):
        run_benchmark(data.iloc[:78].assign(source="ndcu"), holdout, members=("naive",))
    for bad in [holdout.assign(source="wer"), holdout.drop(columns="source")]:
        with pytest.raises(ValueError, match="NDCU"):
            run_benchmark(data.iloc[:78], bad, members=("naive",))
    result = run_benchmark(data.iloc[:78], holdout.iloc[:-1], members=("naive",))
    assert result["primary"].iloc[0].coverage == pytest.approx(337 / 338)
    assert not result["primary"].winner.any()
    assert len(result["pending"]) == 4


def test_calendar_targets_and_purged_split():
    data = panel(80).drop(index=4)
    framed = train_lgbm.direct_frame(data, 1)
    assert pd.isna(framed.loc[framed.cases == 3, "y_future"].item())
    assert framed.loc[framed.cases == 4, "y_future"].item() == 6
    fit, val = train_lgbm.calendar_split(framed, 0.1)
    assert framed.loc[fit, "target_date"].max() < framed.loc[val, "start_date"].min()
    assert set(framed.loc[val, "rdhs_code"]) == {"COL", "GAM"}
    features = walk_forward.calendar_features(data)
    assert pd.isna(features.loc[features.cases == 7, "cases_lag_1"].item())


@pytest.mark.parametrize("name", ["dlinear", "nhits", "ridge", "lightgbm", "catboost", "xgboost"])
def test_picklable_direct_heads(name):
    raw = panel(96)
    raw["cases"] = 4 + raw.week.mod(5) + raw.rdhs_code.map({"COL": 0, "GAM": 3})
    features = walk_forward.calendar_features(raw)
    options = {"epochs": 2} if name in ("dlinear", "nhits") else {}
    fitted = zoo.fit_cases_model(name, features, 4, **options)
    restored = pickle.loads(pickle.dumps(fitted))
    origin = features.loc[features.start_date == features.start_date.max()]
    result = restored(origin, 4)
    assert len(result) == 8 and set(result.model) == {name}
    assert result.y_pred.ge(0).all() and np.isfinite(result.y_pred).all()
    assert result.y_pred.nunique() > 2
    pd.testing.assert_frame_equal(result, fitted(origin, 4))


def test_weather_availability_and_no_ablation_without_win():
    from dengue_ml.forecasting.benchmark import run_benchmark

    data = panel(96, load_rdhs_centroids().rdhs_code)
    weather = data.assign(rainfall_mm=1, temp_c=25, humidity_pct=60)
    weather.loc[weather.week.eq(37) & weather.year.eq(2026), "available_at"] = (
        pd.Timestamp("2026-10-01", tz="Asia/Colombo")
    )
    holdout = data.iloc[-338:].assign(source="ndcu")
    result = run_benchmark(data.iloc[:-338], holdout, weather=weather, members=("naive",))
    assert set(result["primary"].model) == {"naive", "hybrid_h1_naive"}
    first = result["forecasts"].query("model == 'hybrid_h1_naive' and horizon_step == 1")
    assert first.iloc[0].fallback == "weather_unavailable"
