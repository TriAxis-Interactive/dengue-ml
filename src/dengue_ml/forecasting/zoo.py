"""Cases-only direct multi-horizon model zoo (ADR 010; no weather)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from dengue_ml.forecasting.train_lgbm import (
    CASE_FEATURE_COLS,
    CATEGORICAL_FEATURES,
    fit_direct_horizon_models,
    predict_direct_horizon_cases,
)
from dengue_ml.forecasting.walk_forward import Predictor, predict_naive_direct


def make_naive_predictor() -> Predictor:
    def _predict(
        feature_panel: pd.DataFrame,
        origin_rows: pd.DataFrame,
        horizon: int,
    ) -> pd.DataFrame:
        return predict_naive_direct(
            feature_panel, origin_rows, horizon, model_name="naive"
        )

    return _predict


def _matrix_for_sklearn(
    frame: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    rdhs_categories: list[str],
) -> pd.DataFrame:
    missing = [c for c in feature_cols if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if "rdhs_code" not in frame.columns:
        raise ValueError("Missing column: rdhs_code")
    x = frame.loc[:, list(feature_cols)].copy()
    cat = pd.Categorical(frame["rdhs_code"].astype(str), categories=rdhs_categories)
    x["rdhs_code_id"] = cat.codes.astype(int)
    if (x["rdhs_code_id"] < 0).any():
        raise ValueError("origin rdhs_code not seen in training categories")
    return x


def _fit_direct_sklearn(
    train: pd.DataFrame,
    *,
    horizon: int,
    model_factory: Any,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    min_rows: int = 20,
) -> tuple[dict[int, Any], list[str]]:
    base = (
        train.sort_values([group_col, "start_date"], kind="mergesort")
        .reset_index(drop=True)
        .copy()
    )
    rdhs_categories = sorted(base[group_col].astype(str).unique())
    models: dict[int, Any] = {}
    for h in range(1, horizon + 1):
        frame = base.copy()
        frame["y_future"] = frame.groupby(group_col, sort=False)[value_col].shift(-h)
        frame = frame.dropna(
            subset=list(feature_cols) + ["rdhs_code", "y_future", value_col]
        )
        if len(frame) < min_rows:
            raise ValueError(f"Need >= {min_rows} rows for horizon={h}, got {len(frame)}")
        target = frame["y_future"].astype("float64") - frame[value_col].astype("float64")
        x = _matrix_for_sklearn(
            frame, feature_cols=feature_cols, rdhs_categories=rdhs_categories
        )
        model = model_factory()
        model.fit(x.to_numpy(dtype=float), target.to_numpy(dtype=float))
        models[h] = model
    return models, rdhs_categories


def _predict_direct_sklearn(
    models: dict[int, Any],
    origin_rows: pd.DataFrame,
    *,
    horizon: int,
    model_name: str,
    rdhs_categories: list[str],
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    value_col: str = "cases",
) -> pd.DataFrame:
    x = _matrix_for_sklearn(
        origin_rows, feature_cols=feature_cols, rdhs_categories=rdhs_categories
    )
    level = origin_rows[value_col].astype("float64").to_numpy()
    codes = origin_rows["rdhs_code"].astype(str).to_numpy()
    x_np = x.to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    for h in range(1, horizon + 1):
        delta = models[h].predict(x_np)
        pred = np.clip(level + delta, a_min=0.0, a_max=None)
        for code, yhat in zip(codes, pred, strict=True):
            rows.append(
                {
                    "rdhs_code": code,
                    "horizon_step": h,
                    "y_pred": float(yhat),
                    "model": model_name,
                }
            )
    return pd.DataFrame(rows)


def make_ridge_predictor(
    *,
    alpha: float = 1.0,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
) -> Predictor:
    def _predict(
        feature_panel: pd.DataFrame,
        origin_rows: pd.DataFrame,
        horizon: int,
    ) -> pd.DataFrame:
        models, cats = _fit_direct_sklearn(
            feature_panel,
            horizon=horizon,
            model_factory=lambda: Ridge(alpha=alpha),
            feature_cols=feature_cols,
        )
        return _predict_direct_sklearn(
            models,
            origin_rows,
            horizon=horizon,
            model_name="ridge",
            rdhs_categories=cats,
            feature_cols=feature_cols,
        )

    return _predict


def make_lightgbm_predictor(
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    blend_with_naive: float = 0.35,
    interruption_mode: str | None = "exclude",
    **overrides: Any,
) -> Predictor:
    def _predict(
        feature_panel: pd.DataFrame,
        origin_rows: pd.DataFrame,
        horizon: int,
    ) -> pd.DataFrame:
        fit_kwargs = {
            "feature_cols": feature_cols,
            "categorical_cols": CATEGORICAL_FEATURES,
            "interruption_mode": interruption_mode,
            **overrides,
        }
        # Tiny panels (unit tests): relax row floor via max_train_weeks only.
        models = fit_direct_horizon_models(
            feature_panel,
            horizon=horizon,
            **fit_kwargs,
        )
        pred = predict_direct_horizon_cases(
            models,
            origin_rows,
            horizon=horizon,
            feature_cols=feature_cols,
            blend_with_naive=blend_with_naive,
        )
        return pred.rename(columns={"pred_lightgbm": "y_pred"}).assign(model="lightgbm")

    return _predict


def make_xgboost_predictor(
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    **xgb_overrides: Any,
) -> Predictor:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "xgboost is required for the XGB zoo member; add it to project deps"
        ) from exc

    def _factory() -> Any:
        params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:absoluteerror",
            "random_state": 42,
            "n_jobs": -1,
            **xgb_overrides,
        }
        return XGBRegressor(**params)

    def _predict(
        feature_panel: pd.DataFrame,
        origin_rows: pd.DataFrame,
        horizon: int,
    ) -> pd.DataFrame:
        models, cats = _fit_direct_sklearn(
            feature_panel,
            horizon=horizon,
            model_factory=_factory,
            feature_cols=feature_cols,
        )
        return _predict_direct_sklearn(
            models,
            origin_rows,
            horizon=horizon,
            model_name="xgboost",
            rdhs_categories=cats,
            feature_cols=feature_cols,
        )

    return _predict


def make_catboost_predictor(
    *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS,
    **cb_overrides: Any,
) -> Predictor:
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "catboost is required for the CatBoost zoo member; add it to project deps"
        ) from exc

    def _factory() -> Any:
        params = {
            "iterations": 300,
            "learning_rate": 0.05,
            "depth": 6,
            "loss_function": "MAE",
            "random_seed": 42,
            "verbose": False,
            **cb_overrides,
        }
        return CatBoostRegressor(**params)

    def _predict(
        feature_panel: pd.DataFrame,
        origin_rows: pd.DataFrame,
        horizon: int,
    ) -> pd.DataFrame:
        models, cats = _fit_direct_sklearn(
            feature_panel,
            horizon=horizon,
            model_factory=_factory,
            feature_cols=feature_cols,
        )
        return _predict_direct_sklearn(
            models,
            origin_rows,
            horizon=horizon,
            model_name="catboost",
            rdhs_categories=cats,
            feature_cols=feature_cols,
        )

    return _predict


def cases_only_zoo_predictors(
    *,
    members: tuple[str, ...] = ("naive", "ridge", "lightgbm", "xgboost", "catboost"),
    lgbm_overrides: dict[str, Any] | None = None,
) -> dict[str, Predictor]:
    """Build the ADR 010 tabular zoo (cases-only). Neural members are separate."""
    builders = {
        "naive": make_naive_predictor,
        "ridge": make_ridge_predictor,
        "lightgbm": lambda: make_lightgbm_predictor(**(lgbm_overrides or {})),
        "xgboost": make_xgboost_predictor,
        "catboost": make_catboost_predictor,
    }
    unknown = [m for m in members if m not in builders]
    if unknown:
        raise ValueError(f"Unknown zoo members: {unknown}")
    return {name: builders[name]() for name in members}
