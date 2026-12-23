"""Issue next-calendar-week forecasts using only observations available at cutoff."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dengue_ml.data.feature_engineering import (
    load_processed_weekly_cases, load_processed_weekly_weather,
)
from dengue_ml.forecasting.walk_forward import calendar_features
from .export import (
    DEFAULT_HORIZON_WEEKS, DEFAULT_HYBRID_H1_BLEND, RDHS_TO_DISTRICT_CODE,
    risk_level_from_history, simple_confidence_band,
)
from .ledger import COLOMBO, DEFAULT_DB, Ledger, stamp
from .publish import publish_forecast_batch, resolve_publish_config
from .registry import Artifact, HYBRID, MAX_LEAD, train
from .train_lgbm import CASE_FEATURE_COLS, CASE_WEATHER_FEATURE_COLS, predict_direct_horizon_cases

WEEK = timedelta(weeks=1)
DATA = Path("data/processed")


def next_target(now: datetime) -> date:
    local = now.astimezone(COLOMBO).date()
    return local + timedelta(days=7 - local.weekday())


def as_of(reports: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """Return the last complete revision of each closed NDCU week known at now."""
    if not {"source", "available_at"} <= set(reports) or not reports.source.eq("ndcu").all():
        raise ValueError("only NDCU weekly actuals with availability are eligible")
    data = reports.copy()
    data["available_at"] = pd.to_datetime(data.available_at, utc=True, format="ISO8601")
    if data.available_at.isna().any():
        raise ValueError("missing report availability")
    data = data.loc[data.available_at <= now].copy()
    if data.empty:
        return data
    data["cases"] = pd.to_numeric(data.cases, errors="raise")
    if (data.cases.isna() | (data.cases < 0) | (data.cases % 1 != 0)).any():
        raise ValueError("weekly cases must be nonnegative integers")
    for (start, released), group in data.groupby(["start_date", "available_at"], dropna=False):
        if len(group) != 26 or set(group.rdhs_code) != set(RDHS_TO_DISTRICT_CODE):
            raise ValueError(f"incomplete or duplicate NDCU week: {start}")
        year, week, day = start.date().isocalendar()
        if (day != 1 or not group.year.eq(year).all() or not group.week.eq(week).all()
                or not group.end_date.eq(start + timedelta(days=6)).all()
                or released.astimezone(COLOMBO).date() < start.date() + WEEK):
            raise ValueError(f"invalid or unclosed NDCU week: {start}")
    return data.sort_values("available_at").drop_duplicates(["rdhs_code", "start_date"], keep="last")


def _direct(model, cases, weather, leads):
    if min(leads) > MAX_LEAD:
        return {}, "fallback_stale"
    if model.kind == "naive":
        return {}, "naive"
    hybrid = model.kind == HYBRID
    if hybrid and (weather is None or weather.empty):
        return {}, "fallback_missing_weather"
    # Calendar-slot lags keep audited gaps from being treated as consecutive weeks.
    panel = calendar_features(cases, weather if hybrid else None)
    columns = CASE_WEATHER_FEATURE_COLS if hybrid else CASE_FEATURE_COLS
    origin = panel.loc[panel.start_date == cases.start_date.max()]
    if not np.isfinite(origin[list(columns)].to_numpy(dtype=float)).all():
        return {}, "fallback_missing_weather" if hybrid else "fallback_case_gap"
    horizon = min(leads) if hybrid else min(MAX_LEAD, max(leads))
    if hybrid:
        result = predict_direct_horizon_cases(
            model.fitted, origin, horizon=horizon, feature_cols=columns,
            blend_with_naive=DEFAULT_HYBRID_H1_BLEND,
        ).rename(columns={"pred_lightgbm": "y_pred"})
    else:
        result = model.fitted(origin, horizon)
    lookup = {(p.rdhs_code, p.horizon_step): float(p.y_pred) for p in result.itertuples()}
    if len(lookup) != horizon * 26 or not all(np.isfinite(x) and x >= 0 for x in lookup.values()):
        raise ValueError("invalid direct model predictions")
    return lookup, model.kind


def predict(model: Artifact, cases: pd.DataFrame, weather: pd.DataFrame | None,
            target: date) -> pd.DataFrame:
    origin = cases.start_date.max().date()
    delta = (target - origin).days
    if delta <= 0 or delta % 7 or model.cutoff > origin:
        raise ValueError("target must follow a valid model/data cutoff")
    last = cases.loc[cases.start_date == pd.Timestamp(origin)]
    if (len(last) != 26 or set(last.rdhs_code) != set(RDHS_TO_DISTRICT_CODE)
            or not np.isfinite(last.cases).all() or (last.cases < 0).any()):
        raise ValueError("incomplete latest case panel")
    leads = {h: delta // 7 + h - 1 for h in DEFAULT_HORIZON_WEEKS}
    direct, method = _direct(model, cases, weather, leads.values())
    rows = []
    for code, group in cases.sort_values("start_date").groupby("rdhs_code"):
        history = group.cases
        for h, lead in leads.items():
            used = method
            if lead > MAX_LEAD:
                used = "fallback_stale"
            elif model.kind == HYBRID and h > 1:
                used = "naive" if direct else method
            value = direct[code, lead] if direct and used == model.kind else float(history.iloc[-1])
            low, high = simple_confidence_band(value, history, horizon_week=lead)
            rows.append(dict(rdhs_code=code, origin=origin, target=target + WEEK * (h - 1),
                             actual_lead=lead, horizon_week=h, horizon_days=7 * h,
                             predicted_incidence=value, forecast_method=used,
                             risk_level=risk_level_from_history(value, history),
                             confidence_low=low, confidence_high=high))
    return pd.DataFrame(rows)


def _digest(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest() if frame is not None else None


def _closed_by(frame: pd.DataFrame, now: datetime) -> pd.DataFrame:
    """A Monday–Sunday week is usable only after the following Monday 00:00 Colombo."""
    close = (pd.to_datetime(frame.start_date) + pd.Timedelta(days=7)).dt.tz_localize(COLOMBO)
    return frame.loc[close <= now].copy()


def local_history(args, now):
    history = load_processed_weekly_cases(args.history)
    history["source"] = "wer"
    if history.end_date.max() > pd.Timestamp("2026-09-13"):
        raise ValueError("historical base must end by W37; use the timestamped NDCU feed after that")
    return _closed_by(history, now)


def inputs(args, now):
    history = local_history(args, now)
    observed = None
    if args.actuals.exists():
        observed = as_of(load_processed_weekly_cases(args.actuals), now)
        if not observed.empty:
            if observed.start_date.min() <= history.start_date.max():
                raise ValueError("NDCU feed overlaps historical base")
            history = pd.concat([history, observed], ignore_index=True)
    weather = None
    if args.weather.exists():
        weather = load_processed_weekly_weather(args.weather)
        weather = _closed_by(weather, now)
        weather = weather.loc[weather.start_date <= history.start_date.max()]
        if "available_at" in weather:
            release = pd.to_datetime(weather.available_at, utc=True, format="ISO8601")
            weather = weather.loc[release.isna() | (release <= now)]
        if "n_days" in weather:
            weather = weather.loc[weather.n_days == 7]
    if history.empty:
        raise ValueError("no closed weekly observations available at issue time")
    return history, weather, observed


def _clock():
    return datetime.now(timezone.utc)


def issue(log, args, now, clock=_clock):
    local = now.astimezone(COLOMBO)
    if local.weekday() != 6 or local.hour != 23:
        raise ValueError("issue only on Sunday 23:00–23:59 Asia/Colombo")
    cutoff = local.replace(minute=0, second=0, microsecond=0)
    target = next_target(cutoff)
    mode = "shadow" if args.shadow else "live" if args.publish else "rehearsal"
    existing = log.lookup(mode, target, args.shadow or "")
    if existing:
        run = existing["id"]
    else:
        model = log.load(args.shadow) if args.shadow else log.active()
        created = log.db.execute("SELECT created FROM models WHERE version=?", (model.version,)).fetchone()
        if created[0] > stamp(cutoff):
            raise ValueError("model unavailable at forecast deadline")
        cases, weather, _ = inputs(args, cutoff)
        points = predict(model, cases, weather, target)
        generated = clock()
        run = log.stage(mode, model.version, points, generated, {
            "cutoff": stamp(cutoff), "cases": _digest(cases), "weather": _digest(weather),
        })
    if args.publish:
        url, token = resolve_publish_config()
        log.deliver(run, lambda batch: publish_forecast_batch(
            batch, base_url=url, service_token=token), clock)
    methods = [r[0] for r in log.db.execute("SELECT DISTINCT method FROM predictions WHERE issue=?", (run,))]
    return {"run": run, "mode": mode, "target": target.isoformat(), "methods": methods,
            "warning": any(m.startswith("fallback") for m in methods)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "bootstrap", "promote", "rollback", "compare",
                                            "issue", "score", "status", "weather"))
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--history", type=Path, default=DATA / "wer_history.csv")
    parser.add_argument("--actuals", type=Path, default=DATA / "ndcu_actuals.csv")
    parser.add_argument("--weather", type=Path, default=DATA / "weekly_weather.csv")
    parser.add_argument("--kind", default=HYBRID)
    parser.add_argument("--version")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--publish", action="store_true")
    flags.add_argument("--shadow", metavar="VERSION")
    args = parser.parse_args(argv)
    now = _clock()
    with Ledger(args.db) as log:
        if args.action in {"train", "bootstrap", "promote", "rollback", "compare"} and not args.version:
            parser.error("--version is required")
        if args.action == "issue":
            result = issue(log, args, now)
        elif args.action == "compare":
            result = log.comparison(args.version)
        elif args.action == "status":
            result = log.summary()
        elif args.action in {"bootstrap", "promote", "rollback"}:
            log.activate(args.version, args.action, now)
            result = {"active": args.version}
        elif args.action == "score":
            log.score(as_of(load_processed_weekly_cases(args.actuals), now))
            result = log.summary()
        else:
            cases, weather, actuals = inputs(args, now)
            if args.action == "weather":
                from dengue_ml.data.weather import refresh_weekly_weather

                result = refresh_weekly_weather(cases, args.weather)
            else:
                if actuals is not None and not actuals.empty:
                    log.score(actuals)
                # Training stays on the local panel; NDCU weeks update inference and scores only.
                train_cases = local_history(args, now)
                train_weather = None if weather is None else weather.loc[
                    weather.start_date <= train_cases.start_date.max()
                ]
                model = train(args.version, args.kind, train_cases, train_weather)
                log.register(model, json.dumps({
                    "cases": _digest(train_cases), "weather": _digest(train_weather),
                }), _clock())
                result = {"registered": model.version, "cutoff": model.cutoff.isoformat()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
