"""Pooled LightGBM with direct multi-horizon heads (ADR 002).

Default target is Δcases so trees learn increments around the last observed
level (ŷ = y_t + f(x)). That sidesteps tree extrapolation limits on raw levels
and matches the change-from-last-week setup used by other Sri Lanka dengue
case-only models that beat persistence.
"""

from __future__ import annotations

from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from dengue_ml.data.feature_engineering import (
    DEFAULT_LAGS,
    DEFAULT_NEIGHBOR_LAGS,
    DEFAULT_ROLLING_WINDOWS,
    weather_feature_columns,
)

CASE_FEATURE_COLS: tuple[str, ...] = (
    "month",
    "quarter",
    "week_sin",
    "week_cos",
    *(f"cases_lag_{lag}" for lag in DEFAULT_LAGS),
    *(f"cases_roll_mean_{w}" for w in DEFAULT_ROLLING_WINDOWS),
    *(f"cases_roll_std_{w}" for w in DEFAULT_ROLLING_WINDOWS),
    "cases_wow_change",
    "cases_yoy_change",
    "outbreak_flag",
    *(f"neighbor_cases_lag_{lag}" for lag in DEFAULT_NEIGHBOR_LAGS),
)

WEATHER_FEATURE_COLS: tuple[str, ...] = weather_feature_columns()
CASE_WEATHER_FEATURE_COLS: tuple[str, ...] = CASE_FEATURE_COLS + WEATHER_FEATURE_COLS

CATEGORICAL_FEATURES: tuple[str, ...] = ("rdhs_code",)

TargetMode = Literal["delta", "log_residual"]
InterruptionMode = Literal["exclude", "down_weight"]

# COVID-era reporting disruption (Talagala / Epidemiology Unit WER context).
DEFAULT_INTERRUPTION_YEARS: tuple[int, ...] = (2020, 2021, 2022)

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 2.0,
    # Absolute error matches MAE-focused case-count scoring.
    "objective": "regression_l1",
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
}


def make_lgbm_regressor(**overrides: Any) -> lgb.LGBMRegressor:
    """Build a regularized LGBMRegressor for case-count forecasts."""
    params = {**DEFAULT_LGBM_PARAMS, **overrides}
    return lgb.LGBMRegressor(**params)


def _feature_matrix(
    frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    cols = list(feature_cols) + [c for c in categorical_cols if c not in feature_cols]
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns for LightGBM: {missing}")
    x = frame.loc[:, cols].copy()
    for col in categorical_cols:
        if col in x.columns:
            x[col] = x[col].astype("category")
    return x


def _truncate_recent_weeks(
    train: pd.DataFrame,
    *,
    max_train_weeks: int | None,
) -> pd.DataFrame:
    """Keep only the most recent calendar weeks (regime-shift control)."""
    if max_train_weeks is None:
        return train
    if max_train_weeks < 1:
        raise ValueError("max_train_weeks must be >= 1 when set")
    keep_from = train["start_date"].max() - pd.Timedelta(weeks=max_train_weeks - 1)
    return train.loc[train["start_date"] >= keep_from].copy()


def _recency_weights(
    dates: pd.Series,
    *,
    half_life_weeks: float | None,
) -> np.ndarray | None:
    """Exponential sample weights by weeks before the newest train date."""
    if half_life_weeks is None:
        return None
    if half_life_weeks <= 0:
        raise ValueError("half_life_weeks must be > 0 when set")
    ts = pd.to_datetime(dates)
    newest = ts.max()
    age_weeks = (newest - ts).dt.days.to_numpy(dtype=float) / 7.0
    return np.exp(-np.log(2.0) * age_weeks / float(half_life_weeks))


def _apply_interruption_handling(
    frame: pd.DataFrame,
    *,
    interruption_mode: InterruptionMode | None,
    interruption_years: tuple[int, ...],
    interruption_weight: float,
) -> pd.DataFrame:
    """Drop or keep rows in known reporting-interruption years (e.g. COVID)."""
    if interruption_mode is None:
        return frame
    if interruption_mode not in ("exclude", "down_weight"):
        raise ValueError(f"Unknown interruption_mode: {interruption_mode!r}")
    if not interruption_years:
        return frame
    years = pd.to_datetime(frame["start_date"]).dt.year
    in_break = years.isin(interruption_years)
    if interruption_mode == "exclude":
        return frame.loc[~in_break.to_numpy()].copy()
    if interruption_weight < 0:
        raise ValueError("interruption_weight must be >= 0")
    out = frame.copy()
    out["_interruption_weight"] = np.where(in_break.to_numpy(), interruption_weight, 1.0)
    return out


def _combine_sample_weights(
    dates: pd.Series,
    *,
    half_life_weeks: float | None,
    interruption_weights: np.ndarray | None,
) -> np.ndarray | None:
    """Multiply recency and interruption sample weights when either is set."""
    recency = _recency_weights(dates, half_life_weeks=half_life_weeks)
    if recency is None and interruption_weights is None:
        return None
    if recency is None:
        return interruption_weights
    if interruption_weights is None:
        return recency
    return recency * interruption_weights


def direct_frame(
    frame: pd.DataFrame, h: int, group_col: str = "rdhs_code", value_col: str = "cases"
) -> pd.DataFrame:
    """Join on exact covered date: a missing week is never the following week's label."""
    targets = frame[[group_col, "start_date", value_col]].rename(
        columns={"start_date": "target_date", value_col: "y_future"}
    )
    return frame.assign(target_date=frame.start_date + pd.Timedelta(weeks=h)).merge(
        targets, on=[group_col, "target_date"], how="left", validate="one_to_one"
    )


def calendar_split(
    frame: pd.DataFrame, valid_fraction: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out complete origin weeks and purge training labels touching that fold."""
    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between zero and one")
    dates = sorted(frame.start_date.unique())
    boundary = dates[-max(1, int(np.ceil(len(dates) * valid_fraction)))]
    fit = (frame.target_date < boundary).to_numpy()
    valid = (frame.start_date >= boundary).to_numpy()
    if not fit.any() or not valid.any():
        raise ValueError("Not enough calendar weeks for a purged validation fold")
    return fit, valid


def fit_direct_horizon_models(
    train: pd.DataFrame,
    *,
    horizon: int,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_FEATURES,
    valid_fraction: float = 0.1,
    early_stopping_rounds: int = 40,
    target_mode: TargetMode = "delta",
    max_train_weeks: int | None = 260,
    half_life_weeks: float | None = 104.0,
    interruption_mode: InterruptionMode | None = None,
    interruption_years: tuple[int, ...] = DEFAULT_INTERRUPTION_YEARS,
    interruption_weight: float = 0.3,
    **model_overrides: Any,
) -> dict[int, lgb.LGBMRegressor]:
    """
    Fit one pooled model per horizon h=1..H.

    target_mode:
      - "delta": y_{t+h} - y_t  (default; predict last + Δ)
      - "log_residual": log1p(y_{t+h}) - log1p(y_t)

    interruption_mode (COVID / reporting breaks):
      - None: ignore (legacy Module 2 behavior)
      - "exclude": drop rows in interruption_years from training
      - "down_weight": multiply sample weights by interruption_weight in those years
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if target_mode not in ("delta", "log_residual"):
        raise ValueError(f"Unknown target_mode: {target_mode!r}")

    base = _truncate_recent_weeks(train, max_train_weeks=max_train_weeks)
    base = (
        base.sort_values(["start_date", group_col], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    models: dict[int, lgb.LGBMRegressor] = {}

    for h in range(1, horizon + 1):
        frame = direct_frame(base, h, group_col, value_col)
        if interruption_mode == "exclude":
            frame = frame.loc[~frame.target_date.dt.year.isin(interruption_years)].copy()
        frame["y_level"] = frame[value_col]
        frame = frame.dropna(
            subset=list(feature_cols) + list(categorical_cols) + ["y_future", "y_level"]
        )
        frame = _apply_interruption_handling(
            frame,
            interruption_mode=interruption_mode,
            interruption_years=interruption_years,
            interruption_weight=interruption_weight,
        )
        if len(frame) < 50:
            raise ValueError(f"Need >= 50 rows for horizon={h}, got {len(frame)}")

        if target_mode == "delta":
            target = frame["y_future"].astype("float64") - frame["y_level"].astype(
                "float64"
            )
        else:
            target = np.log1p(frame["y_future"]) - np.log1p(frame["y_level"])

        x = _feature_matrix(
            frame, feature_cols=feature_cols, categorical_cols=categorical_cols
        )
        interruption_w = (
            frame["_interruption_weight"].to_numpy(dtype=float)
            if "_interruption_weight" in frame.columns
            else None
        )
        weights = _combine_sample_weights(
            frame["start_date"],
            half_life_weeks=half_life_weeks,
            interruption_weights=interruption_w,
        )

        fit, valid = calendar_split(frame, valid_fraction)
        x_fit, y_fit = x.loc[fit], target.loc[fit]
        x_val, y_val = x.loc[valid], target.loc[valid]
        w_fit = None if weights is None else weights[fit]
        w_val = None if weights is None else weights[valid]

        model = make_lgbm_regressor(**model_overrides)
        callbacks = [
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ]
        fit_kwargs: dict[str, Any] = {
            "eval_X": x_val,
            "eval_y": y_val,
            "callbacks": callbacks,
        }
        if w_fit is not None:
            fit_kwargs["sample_weight"] = w_fit
            fit_kwargs["eval_sample_weight"] = [w_val]
        model.fit(x_fit, y_fit, **fit_kwargs)
        # The stopping iteration is selected entirely before the declared cutoff.
        # Reclaim the validation and purged rows once, never during inference.
        rounds = model.best_iteration_
        model = make_lgbm_regressor(**{**model_overrides, "n_estimators": rounds})
        model.fit(x, target, sample_weight=weights)
        # Stash mode for predictors that receive the model dict alone.
        model._dengue_target_mode = target_mode  # type: ignore[attr-defined]
        models[h] = model

    return models


def predict_direct_horizon_cases(
    models: dict[int, lgb.LGBMRegressor],
    origin_rows: pd.DataFrame,
    *,
    horizon: int,
    value_col: str = "cases",
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_FEATURES,
    blend_with_naive: float = 0.35,
    target_mode: TargetMode | None = None,
) -> pd.DataFrame:
    """
    Predict h=1..H case counts from origin feature rows (one row per unit).

    Returns long frame: rdhs_code, horizon_step, pred_lightgbm.
    For delta mode: ŷ = clip(y_t + Δ̂, 0). Optional blend toward flat naïve.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    missing_h = [h for h in range(1, horizon + 1) if h not in models]
    if missing_h:
        raise ValueError(f"Missing models for horizons: {missing_h}")

    inferred = getattr(models[1], "_dengue_target_mode", None)
    mode: TargetMode = target_mode or inferred or "delta"
    if mode not in ("delta", "log_residual"):
        raise ValueError(f"Unknown target_mode: {mode!r}")

    origin = origin_rows.copy()
    x = _feature_matrix(
        origin, feature_cols=feature_cols, categorical_cols=categorical_cols
    )
    level = origin[value_col].astype("float64").to_numpy()
    codes = origin["rdhs_code"].to_numpy()

    rows: list[dict[str, object]] = []
    alpha = float(np.clip(blend_with_naive, 0.0, 1.0))
    for h in range(1, horizon + 1):
        raw = models[h].predict(x)
        if mode == "delta":
            model_pred = level + raw
        else:
            model_pred = np.expm1(np.log1p(level) + raw)
        model_pred = np.clip(model_pred, a_min=0.0, a_max=None)
        naive_level = np.clip(level, a_min=0.0, a_max=None)
        blended = (1.0 - alpha) * model_pred + alpha * naive_level
        for code, pred in zip(codes, blended, strict=True):
            rows.append(
                {
                    "rdhs_code": code,
                    "horizon_step": h,
                    "pred_lightgbm": float(pred),
                }
            )
    return pd.DataFrame(rows)


# Back-compat wrappers used by older per-unit path / tests
def fit_lgbm_on_cases(
    train: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    target_col: str = "cases",
    **model_overrides: Any,
) -> lgb.LGBMRegressor:
    """Fit a simple level model (legacy helper). Prefer fit_direct_horizon_models."""
    frame = train.dropna(subset=list(feature_cols) + [target_col]).copy()
    if "rdhs_code" in frame.columns:
        x = _feature_matrix(frame, feature_cols=feature_cols)
    else:
        x = frame.loc[:, list(feature_cols)]
    y = np.log1p(frame[target_col].astype("float64"))
    if len(x) < 20:
        raise ValueError(f"Need >= 20 complete training rows, got {len(x)}")
    model = make_lgbm_regressor(**model_overrides)
    model.fit(x, y)
    return model


def predict_lgbm_cases(
    model: lgb.LGBMRegressor,
    frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
) -> pd.Series:
    """Predict non-negative case levels from a legacy log1p level model."""
    preds = pd.Series(np.nan, index=frame.index, dtype="float64")
    cols = list(feature_cols)
    usable = frame.dropna(subset=cols)
    if usable.empty:
        return preds
    if "rdhs_code" in frame.columns:
        x = _feature_matrix(usable, feature_cols=feature_cols)
    else:
        x = usable.loc[:, cols]
    raw = np.expm1(model.predict(x))
    preds.loc[usable.index] = np.clip(raw, a_min=0.0, a_max=None)
    return preds
