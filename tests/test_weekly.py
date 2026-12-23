from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from dengue_ml.data.preprocessing import RDHS_CODE_MAP
from dengue_ml.forecasting import weekly
from dengue_ml.forecasting.ledger import Ledger
from dengue_ml.forecasting.registry import Artifact


def panel(start, count=10):
    return pd.DataFrame([
        dict(year=start.isocalendar().year, week=start.isocalendar().week,
             start_date=pd.Timestamp(start), end_date=pd.Timestamp(start + timedelta(days=6)),
             district=name, rdhs_code=code, cases=count)
        for name, code in RDHS_CODE_MAP.items()
    ])


DAY = date(2026, 9, 7)
NOW = datetime.fromisoformat("2026-09-20T23:00:00+05:30")


def report(start, count=10, delay=8):
    available = datetime.combine(start + timedelta(days=delay), NOW.timetz())
    return panel(start, count).assign(source="ndcu", available_at=available.isoformat())


def test_asof_closed_revisions_and_source():
    df = pd.concat([report(DAY), report(DAY, 30, 15), report(DAY + timedelta(weeks=1))])
    visible = weekly.as_of(df, NOW)
    assert len(visible) == 26 and set(visible.cases) == {10}
    assert set(weekly.as_of(df, NOW + timedelta(days=5)).cases) == {10, 30}
    for invalid in [report(DAY).iloc[1:], report(DAY).assign(source="wer"),
                    report(DAY, -1), report(DAY, 1.2), report(DAY, delay=3)]:
        with pytest.raises(ValueError):
            weekly.as_of(invalid, NOW)


def test_schedule_and_gap_fallback():
    history = pd.concat([panel(DAY - timedelta(weeks=2)), panel(DAY, 20)])
    model = Artifact("hybrid", "hybrid_h1_naive", DAY, None)
    target = weekly.next_target(NOW)
    assert target == date(2026, 9, 21)
    assert weekly.next_target(datetime.fromisoformat("2026-12-27T17:30:00Z")) == date(2026, 12, 28)
    points = weekly.predict(model, history, None, target)
    assert set(points.actual_lead) == {2, 3, 5}
    assert set(points.horizon_week) == {1, 2, 4}
    assert set(points.predicted_incidence) == {20}
    assert set(points.forecast_method) == {"fallback_missing_weather"}
    stale = weekly.predict(model, history, None, target + timedelta(weeks=8))
    assert set(stale.forecast_method) == {"fallback_stale"}


def test_published_retry_restart_and_revision(tmp_path):
    db = tmp_path / "ledger.db"
    target = weekly.next_target(NOW)
    model = Artifact("baseline", "naive", DAY, None)
    points = weekly.predict(model, panel(DAY), None, target)
    calls = []

    def send(batch):
        calls.append(batch)
        return {"accepted": True, "count": 75}

    with Ledger(db) as log:
        run = log.stage("live", model.version, points, NOW, {"cases": "snapshot"})
        with pytest.raises(ValueError):
            log.deliver(run, lambda b: {"accepted": True, "count": 1}, lambda: NOW)
        assert log.summary()["accepted"] == 0
    with Ledger(db) as log:
        assert log.lookup("live", target)["id"] == run
        log.deliver(run, send, lambda: NOW)
        log.deliver(run, send, lambda: NOW)
        assert len(calls) == 1 and len(calls[0]["items"]) == 75
        following = target + timedelta(weeks=1)
        run2 = log.stage("live", model.version, weekly.predict(model, panel(DAY, 40), None, following),
                         NOW + timedelta(weeks=1), {})
        log.deliver(run2, send, lambda: NOW + timedelta(weeks=1))
        actual = report(target, 15)
        for _ in range(2):
            log.score(weekly.as_of(actual, NOW + timedelta(weeks=2)))
        snap = log.summary()
        assert snap["accepted"] == 2
        assert snap["next_week"]["n"] == 25
        assert snap["next_week"]["mae"] == pytest.approx(5.2)
        assert snap["rdhs_next_week"]["n"] == 26
        log.score(weekly.as_of(report(target, 17, 10), NOW + timedelta(weeks=2)))
        log.score(weekly.as_of(actual, NOW + timedelta(weeks=2)))
        assert log.summary()["next_week"]["mae"] == pytest.approx(7.28)
        assert log.summary()["next_week"]["n"] == 25


def test_late_and_unpublished_excluded(tmp_path):
    target = weekly.next_target(NOW)
    model = Artifact("baseline", "naive", DAY, None)
    points = weekly.predict(model, panel(DAY), None, target)
    with Ledger(tmp_path / "ledger.db") as log:
        run = log.stage("live", "baseline", points, NOW, {})
        with pytest.raises(ValueError, match="late"):
            log.deliver(run, lambda batch: pytest.fail("late POST"), lambda: NOW + timedelta(hours=1))
        log.stage("shadow", "test", points, NOW, {})
        log.score(weekly.as_of(report(target), NOW + timedelta(weeks=2)))
        assert log.summary()["next_week"]["n"] == 0


def test_artifacts_immutable_and_explicit(tmp_path):
    with Ledger(tmp_path / "ledger.db") as log:
        model = Artifact("v1", "hybrid_h1_naive", DAY, {1: "weights"})
        log.register(model, "input", NOW)
        assert log.load("v1") == model
        with pytest.raises(ValueError):
            log.register(model, "replacement", NOW)
        with pytest.raises(ValueError):
            log.active()
        log.activate("v1", "bootstrap", NOW)
        log.register(Artifact("v2", "ridge", DAY, None), "input", NOW)
        with pytest.raises(ValueError, match="shadow"):
            log.activate("v2", "promote", NOW)
        assert log.active().version == "v1"


def test_weather_incomplete_day_is_not_zero_and_retry_is_safe(tmp_path, monkeypatch):
    from dengue_ml.data import weather

    path = tmp_path / "weather.csv"
    dates = pd.date_range(DAY, periods=7)
    daily = pd.DataFrame([
        dict(rdhs_code=code, date=d, PRECTOTCORR=2.0, T2M=27.0, RH2M=70.0)
        for code in RDHS_CODE_MAP.values() for d in dates
    ])
    daily.loc[0, "T2M"] = float("nan")
    monkeypatch.setattr(weather, "fetch_daily_weather_for_centroids", lambda *a, **kw: daily)
    with pytest.raises(ValueError, match="incomplete"):
        weather.refresh_weekly_weather(panel(DAY), path)
    assert not path.exists()
    daily.loc[0, "T2M"] = 26.0
    assert weather.refresh_weekly_weather(panel(DAY), path)["weeks_added"] == 1
    assert weather.refresh_weekly_weather(panel(DAY), path)["weeks_added"] == 0
    out = pd.read_csv(path)
    assert len(out) == 26 and set(out.rainfall_mm) == {14}
    assert out.available_at.notna().all()


def test_issue_delayed_direct_model_and_rollback(tmp_path):
    from dengue_ml.forecasting.registry import train

    history = pd.concat([panel(DAY - timedelta(weeks=i), 90 - i) for i in range(80)])
    fitted = train("ridge-1", "ridge", history, None)
    with Ledger(tmp_path / "ledger.db") as log:
        log.register(Artifact("v1", "hybrid_h1_naive", DAY, None), "input", NOW)
        log.activate("v1", "bootstrap", NOW)
        log.register(fitted, "inputs", NOW)
        target = weekly.next_target(NOW)
        direct = weekly.predict(log.load("ridge-1"), history, None, target)
        assert set(direct.forecast_method) == {"ridge"}
        assert direct.loc[direct.actual_lead == 2, "predicted_incidence"].mean() == pytest.approx(92)
        live = weekly.predict(log.active(), history, None, target)
        run = log.stage("live", "v1", live, NOW, {})
        log.deliver(run, lambda batch: {"accepted": True, "count": 75}, lambda: NOW)
        log.stage("shadow", "ridge-1", direct, NOW, {})
        later = NOW + timedelta(weeks=2)
        log.score(weekly.as_of(report(target, 92), later))
        assert log.comparison("ridge-1")["weeks"] == 1
        log.activate("ridge-1", "promote", later)
        assert log.active().version == "ridge-1"
        log.activate("v1", "rollback", later)
        assert log.active().version == "v1"


def test_sunday_issue_excludes_the_still_open_week(tmp_path):
    history = pd.concat([panel(DAY - timedelta(weeks=1), 11), panel(DAY, 20)])
    path = tmp_path / "history.csv"
    history.to_csv(path, index=False)
    args = type("Args", (), {
        "history": path, "actuals": tmp_path / "missing.csv", "weather": tmp_path / "missing-weather.csv",
    })()
    sunday = datetime.fromisoformat("2026-09-13T23:00:00+05:30")
    closed, _, _ = weekly.inputs(args, sunday)
    assert closed.start_date.max() == pd.Timestamp("2026-08-31")
    monday = datetime.fromisoformat("2026-09-14T00:00:00+05:30")
    opened, _, _ = weekly.inputs(args, monday)
    assert opened.start_date.max() == pd.Timestamp(DAY)
