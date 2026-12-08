"""Case-only LightGBM regressor using lag/calendar features (ADR 002)."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from dengue_ml.data.feature_engineering import DEFAULT_LAGS

CASE_FEATURE_COLS: tuple[str, ...] = (
    "month",
    "quarter",
    "week_sin",
    "week_cos",
    *(f"cases_lag_{lag}" for lag in DEFAULT_LAGS),
)

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 120,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "random_state": 42,
    "verbosity": -1,
    "n_jobs": -1,
}


def make_lgbm_regressor(**overrides: Any) -> lgb.LGBMRegressor:
    """Build a regularized LGBMRegressor for weekly case counts."""
    params = {**DEFAULT_LGBM_PARAMS, **overrides}
    return lgb.LGBMRegressor(**params)


def _xy(
    frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    target_col: str = "cases",
) -> tuple[pd.DataFrame, pd.Series]:
    cols = list(feature_cols)
    missing = [c for c in cols + [target_col] if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns for LightGBM: {missing}")
    clean = frame.dropna(subset=cols + [target_col]).copy()
    return clean.loc[:, cols], clean.loc[:, target_col].astype("float64")


def fit_lgbm_on_cases(
    train: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    target_col: str = "cases",
    **model_overrides: Any,
) -> lgb.LGBMRegressor:
    """Fit LightGBM on rows with complete lag/calendar features."""
    x_train, y_train = _xy(train, feature_cols=feature_cols, target_col=target_col)
    if len(x_train) < 20:
        raise ValueError(f"Need >= 20 complete training rows, got {len(x_train)}")
    model = make_lgbm_regressor(**model_overrides)
    model.fit(x_train, y_train)
    return model


def predict_lgbm_cases(
    model: lgb.LGBMRegressor,
    frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
) -> pd.Series:
    """
    Predict cases for rows in `frame`.

    Rows with missing features get NaN predictions (aligned to frame.index).
    Predictions are clipped at 0 (case counts cannot be negative).
    """
    cols = list(feature_cols)
    preds = pd.Series(np.nan, index=frame.index, dtype="float64")
    usable = frame.dropna(subset=cols)
    if usable.empty:
        return preds
    raw = model.predict(usable.loc[:, cols])
    preds.loc[usable.index] = np.clip(raw, a_min=0.0, a_max=None)
    return preds
