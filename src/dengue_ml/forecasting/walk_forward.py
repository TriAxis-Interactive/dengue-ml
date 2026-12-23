"""Frozen direct forecasts on the calendar, with ideal or as-of weekly reveals."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from dengue_ml.data import feature_engineering as fe
from dengue_ml.data.actuals_source import TRAIN_CUT_WEEK, TRAIN_CUT_YEAR, assert_no_holdout_leakage
from dengue_ml.forecasting.train_lgbm import WEATHER_FEATURE_COLS
from dengue_ml.forecasting.zoo import HYBRID, Recipe
from dengue_ml.utils.metrics import walk_forward_metric_suite

Predictor = Callable[[pd.DataFrame, pd.DataFrame, int], pd.DataFrame]
KEY = ["rdhs_code", "start_date"]
ZONE = "Asia/Colombo"
WEEK = pd.Timedelta(weeks=1)
MAX_LEAD = 8


def predict_naive_direct(feature_panel, origin_rows, horizon, *, group_col="rdhs_code",
                         value_col="cases", model_name="naive"):
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return pd.DataFrame({
        "rdhs_code": np.repeat(origin_rows[group_col].to_numpy(), horizon),
        "horizon_step": np.tile(np.arange(1, horizon + 1), len(origin_rows)),
        "y_pred": np.repeat(origin_rows[value_col].to_numpy(dtype=float), horizon),
        "model": model_name,
    })


def calendar_features(cases, weather=None, **kwargs):
    """Pad missing weekly slots only for lag calculation; retain exact covered dates.

    Historical WER starts on Saturday/Sunday before switching to Monday. Assign
    the nearest Monday slot for *lags only*, never for targets or stored dates.
    """
    frame = cases.copy()
    frame["_slot"] = (frame.start_date + pd.Timedelta(days=3)).dt.to_period("W-SUN").dt.start_time
    slots = pd.date_range(frame._slot.min(), frame._slot.max(), freq="7D")
    grid = pd.MultiIndex.from_product([frame.rdhs_code.unique(), slots],
                                      names=["rdhs_code", "_slot"])
    frame = frame.set_index(["rdhs_code", "_slot"]).reindex(grid).reset_index()
    frame["start_date"] = frame.start_date.fillna(frame._slot)
    frame = fe.add_calendar_features(frame)
    frame = fe.add_case_lags(frame, lags=kwargs.get("lags", fe.DEFAULT_LAGS))
    frame = fe.add_rolling_case_features(frame, windows=kwargs.get("rolling_windows", fe.DEFAULT_ROLLING_WINDOWS))
    frame = fe.add_change_and_outbreak_features(frame)
    # Vectorized equivalent of the project neighbor lookup, including missing observations.
    neighbors = fe.build_neighbor_map(fe.load_rdhs_centroids(kwargs.get("centroids_path")),
                                      k=kwargs.get("neighbor_k", fe.DEFAULT_NEIGHBOR_K))
    for lag in kwargs.get("neighbor_lags", fe.DEFAULT_NEIGHBOR_LAGS):
        wide = frame.pivot(index="_slot", columns="rdhs_code", values=f"cases_lag_{lag}")
        means = pd.DataFrame({
            code: wide.reindex(columns=neighbors.get(code, [])).mean(axis=1)
            for code in wide.columns
        })
        frame[f"neighbor_cases_lag_{lag}"] = pd.to_numeric(
            pd.Series(means.loc[slots, frame.rdhs_code.unique()].to_numpy().T.ravel()),
            errors="coerce",
        ).astype(float).to_numpy()
    if weather is not None:
        frame = frame.merge(weather[[*KEY, *fe.WEATHER_VALUE_COLS]], on=KEY, how="left",
                            validate="one_to_one")
        frame = fe.add_weather_rolling_features(fe.add_weather_lags(frame))
    return frame.loc[frame.cases.notna()].drop(columns="_slot").reset_index(drop=True)


def _prepare(frame, *, weather=False):
    frame = frame.copy()
    frame["start_date"] = pd.to_datetime(frame.start_date)
    if frame[KEY].isna().any().any():
        raise ValueError("Missing observation key")
    if not weather:
        if "source" in frame and not frame.source.fillna("").isin(["wer", "ndcu"]).all():
            raise ValueError("Labels must be local training history or NDCU weekly actuals")
        y = pd.to_numeric(frame.cases, errors="raise")
        if not (np.isfinite(y) & y.ge(0) & y.mod(1).eq(0)).all():
            raise ValueError("Cases must be nonnegative integers")
        frame["cases"] = y
    if weather and "n_days" in frame:
        frame = frame.loc[frame.n_days.eq(7)].copy()
    if "available_at" not in frame:
        frame["available_at"] = pd.NaT
    release = frame.available_at
    if not release.dropna().astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
        raise ValueError("available_at must include a timezone")
    release = pd.to_datetime(release, utc=True, format="ISO8601")
    frame["_simulated"] = release.isna()
    assumed = (frame.start_date + WEEK).dt.tz_localize(ZONE).dt.tz_convert("UTC")
    frame["_release"] = release.fillna(assumed)
    if frame.duplicated([*KEY, "_release"]).any():
        raise ValueError("Duplicate or ambiguous observation revision")
    return frame.sort_values("_release", kind="stable")


def _as_of(frame, target, issue, *, ideal=False):
    past = frame.loc[frame.start_date < target]
    eligible = past._release.le(issue)
    if ideal:
        # Perfect reporting on first reveal does not imply clairvoyant corrections.
        eligible |= ~past.duplicated(KEY)
    return past.loc[eligible].drop_duplicates(KEY, keep="last")


def _issue(name, model, origin, count, delay, features):
    """Map observed leads back to product horizons without recursive imputation."""
    steps = min(delay + count, MAX_LEAD)
    fallback = predict_naive_direct(None, origin, count, model_name=name)
    fallback["direct_lead"] = fallback.horizon_step + delay
    fallback["fallback"] = ""
    unsupported = fallback.direct_lead.gt(MAX_LEAD)
    fallback.loc[unsupported, "fallback"] = "unsupported_lead"
    active = ~unsupported
    if name == HYBRID:
        active &= fallback.horizon_step.eq(1)
        steps = min(delay + 1, MAX_LEAD)
    if not active.any():
        return fallback
    for feature_set, reason in (
        ([c for c in features if c not in WEATHER_FEATURE_COLS], "case_gap"),
        ([c for c in features if c in WEATHER_FEATURE_COLS], "weather_unavailable"),
    ):
        missing = origin.loc[origin[feature_set].isna().any(axis=1), "rdhs_code"]
        mask = active & fallback.rdhs_code.isin(missing)
        fallback.loc[mask, "fallback"] = reason
        active &= ~mask
    if not active.any():
        return fallback
    selected = origin.loc[origin.rdhs_code.isin(fallback.loc[active, "rdhs_code"])]
    preds = model(selected.copy(), steps)
    lookup = preds.set_index(["rdhs_code", "horizon_step"]).y_pred
    if not lookup.index.is_unique:
        raise ValueError(f"{name}: duplicate forecast keys")
    keys = pd.MultiIndex.from_frame(fallback.loc[active, ["rdhs_code", "direct_lead"]])
    values = lookup.reindex(keys).to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name}: missing or invalid forecast")
    fallback.loc[active, "y_pred"] = values
    return fallback


def _summary(scored, keys):
    rows = []
    for key, group in scored.groupby(keys, sort=True):
        rows.append({**dict(zip(keys, key, strict=True)), "n_scored": len(group),
                     **walk_forward_metric_suite(group.y_true, group.y_pred)})
    return pd.DataFrame(rows, columns=[*keys, "n_scored", "mae", "mse", "rmse", "rmsle", "r2"])


def run_cases_only_walk_forward(
    train: pd.DataFrame, holdout: pd.DataFrame, *,
    predictors: dict[str, Predictor] | None = None, horizon: int = 4,
    group_col: str = "rdhs_code", value_col: str = "cases",
    train_cut_year: int = TRAIN_CUT_YEAR, train_cut_week: int = TRAIN_CUT_WEEK,
    build_features: bool = True, feature_kwargs: dict[str, Any] | None = None,
    deadline: bool = False, weather: pd.DataFrame | None = None,
    first_target=None, last_target=None,
) -> dict[str, pd.DataFrame]:
    """Fit recipes once, then issue from as-of inputs. Legacy predictors get frozen history."""
    if horizon < 1 or train.empty or (holdout.empty and last_target is None):
        raise ValueError("Need positive horizon, training history and a replay window")
    rename = {group_col: "rdhs_code", value_col: "cases"}
    train = _prepare(train.rename(columns=rename))
    holdout = _prepare(holdout.rename(columns=rename))
    assert_no_holdout_leakage(train, holdout, train_cut_year=train_cut_year,
                              train_cut_week=train_cut_week)
    first = pd.Timestamp(first_target or train.start_date.max() + WEEK)
    last = pd.Timestamp(last_target or holdout.start_date.max())
    if (train.start_date.max() >= first or first > last or (last - first) % WEEK
            or (deadline and first.day_of_week != 0)
            or not holdout.start_date.between(first, last).all()
            or ((holdout.start_date - first) % WEEK != pd.Timedelta(0)).any()):
        raise ValueError("Holdout must be on the weekly calendar strictly after training")
    data = pd.concat([train, holdout], ignore_index=True).sort_values("_release", kind="stable")
    wx = _prepare(weather, weather=True) if weather is not None else None
    simulated = bool(data._simulated.any() or (wx is not None and wx._simulated.any()))
    recipes = predictors or {"naive": Recipe("naive")}
    max_steps = MAX_LEAD

    def inputs(target, issue, *, fitting=False):
        cases = _as_of(data, target, issue, ideal=not deadline)
        if cases.empty:
            raise ValueError("No weekly observations available at first deadline")
        if not build_features:
            return cases
        if not fitting:
            oldest_origin = cases.groupby("rdhs_code").start_date.max().min()
            cases = cases.loc[cases.start_date >= oldest_origin - 54 * WEEK]
        observed_weather = None if wx is None else _as_of(wx, target, issue)
        return calendar_features(cases, observed_weather, **(feature_kwargs or {}))

    cutoff = first.tz_localize(ZONE) - pd.Timedelta(hours=1)
    frozen = inputs(first, cutoff, fitting=True)
    models = {}
    for name, recipe in recipes.items():
        if isinstance(recipe, Recipe):
            models[name] = recipe.fit(frozen, max_steps)
        else:
            models[name] = partial(recipe, frozen)
    issues = []
    for target in pd.date_range(first, last, freq="7D"):
        issued_at = target.tz_localize(ZONE) - pd.Timedelta(hours=1)
        panel = frozen if target == first else inputs(target, issued_at)
        latest = panel.sort_values("start_date").drop_duplicates("rdhs_code", keep="last")
        count = min(horizon, 1 + (last - target) // WEEK)
        for date, origin in latest.groupby("start_date"):
            if (target - date) % WEEK:
                raise ValueError("Origin must align to the target calendar")
            delay = (target - date) // WEEK - 1
            for name, model in models.items():
                rows = _issue(name, model, origin, count, delay, getattr(model, "features", ()))
                rows["origin_date"] = date
                rows["origin_year"] = int(origin.year.iloc[0])
                rows["origin_week"] = int(origin.week.iloc[0])
                rows["target_date"] = target + pd.to_timedelta((rows.horizon_step - 1) * 7, unit="D")
                rows["issued_at"] = issued_at
                rows["fit_cutoff"] = frozen.start_date.max()
                rows["simulated_availability"] = simulated
                rows["mode"] = "deadline" if deadline else "fixed"
                issues.append(rows)
    forecasts = pd.concat(issues, ignore_index=True)
    truth = holdout.drop_duplicates(KEY, keep="last")[["rdhs_code", "start_date", "cases"]]
    merged = forecasts.merge(truth.rename(columns={"start_date": "target_date", "cases": "y_true"}),
                             on=["rdhs_code", "target_date"], how="left", validate="many_to_one")
    scored = merged.loc[merged.y_true.notna()].copy()
    scored["reveal_date"] = scored.target_date
    scored["absolute_error"] = (scored.y_true - scored.y_pred).abs()
    return {
        "forecasts": forecasts, "scored": scored, "pending": merged.loc[merged.y_true.isna()],
        "origin_summary": _summary(scored, ["model", "issued_at", "origin_date", "target_date", "horizon_step"]),
        "model_summary": _summary(scored, ["model"]),
        "horizon_summary": _summary(scored, ["model", "horizon_step"]),
        "week_summary": _summary(scored, ["model", "target_date", "horizon_step"]),
        "rdhs_summary": _summary(scored, ["model", "rdhs_code", "horizon_step"]),
    }


def default_cases_only_predictors(*, include_lightgbm=True, lgbm_overrides=None):
    out = {"naive": Recipe("naive")}
    if include_lightgbm:
        out["lightgbm"] = Recipe("lightgbm", lgbm_overrides or {})
    return out
