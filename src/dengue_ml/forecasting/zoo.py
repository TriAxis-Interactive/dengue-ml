"""Direct case forecasters. A recipe is reusable; a fitted artifact is immutable."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from dengue_ml.forecasting.train_lgbm import (
    CASE_FEATURE_COLS,
    CASE_WEATHER_FEATURE_COLS,
    WEATHER_FEATURE_COLS,
    direct_frame,
    fit_direct_horizon_models,
    predict_direct_horizon_cases,
)

CASES_MODELS = ("naive", "ridge", "lightgbm", "xgboost", "catboost", "nhits", "dlinear")
HYBRID = "hybrid_h1_naive"


def _regressor(name: str, overrides: dict[str, Any]):
    if name == "ridge":
        return Ridge(**overrides)
    if name == "xgboost":
        from xgboost import XGBRegressor

        params = dict(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                      colsample_bytree=0.8, objective="reg:absoluteerror", random_state=42,
                      n_jobs=2)
        return XGBRegressor(**{**params, **overrides})
    from catboost import CatBoostRegressor

    params = dict(iterations=300, learning_rate=0.05, depth=6, loss_function="MAE",
                  random_seed=42, verbose=False, allow_writing_files=False, thread_count=2)
    return CatBoostRegressor(**{**params, **overrides})


def _matrix(rows, features, categories):
    ids = pd.Categorical(rows.rdhs_code, categories=categories).codes
    if (ids < 0).any():
        raise ValueError("origin rdhs_code not seen in training categories")
    return np.column_stack([rows[list(features)].to_numpy(dtype=float), ids])


@dataclass
class FittedCasesModel:
    name: str
    horizon: int
    features: tuple[str, ...]
    heads: Any = None
    categories: tuple[str, ...] = ()
    blend: float = 0.35

    def __call__(self, origin_rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
        if not 1 <= horizon <= self.horizon:
            raise ValueError(f"Unsupported horizon {horizon}")
        rows = origin_rows.reset_index(drop=True)
        level = rows.cases.to_numpy(dtype=float)
        values = np.repeat(level[:, None], horizon, axis=1)
        if self.name != "naive":
            if rows[list(self.features)].isna().any().any():
                raise ValueError("Incomplete origin features; select eligible rows before inference")
            if self.name in ("lightgbm", HYBRID):
                preds = predict_direct_horizon_cases(
                    self.heads, rows, horizon=horizon, feature_cols=self.features,
                    blend_with_naive=self.blend,
                )
                values = preds.pred_lightgbm.to_numpy().reshape(horizon, -1).T
            elif self.name in ("dlinear", "nhits"):
                values = self.heads.predict(rows)[:, :horizon]
            else:
                x = _matrix(rows, self.features, self.categories)
                for step in range(horizon):
                    values[:, step] += self.heads[step + 1].predict(x)
        return pd.DataFrame({
            "rdhs_code": np.repeat(rows.rdhs_code.to_numpy(), horizon),
            "horizon_step": np.tile(np.arange(1, horizon + 1), len(rows)),
            "y_pred": values.clip(min=0).ravel(), "model": self.name,
        })


def fit_cases_model(
    name: str, panel: pd.DataFrame, horizon: int, *,
    feature_cols: tuple[str, ...] = CASE_FEATURE_COLS, **options: Any,
) -> FittedCasesModel:
    """Fit a picklable (origin_rows, horizon) callable, with no future panel dependency."""
    if name not in (*CASES_MODELS, HYBRID) or horizon < 1:
        raise ValueError(f"Unknown model or invalid horizon: {name}, {horizon}")
    if "source" in panel and not panel.source.eq("wer").all():
        raise ValueError("Only WER labels are permitted")
    if name == "naive":
        return FittedCasesModel(name, horizon, ())
    if name == HYBRID:
        feature_cols = CASE_WEATHER_FEATURE_COLS
    if name in ("nhits", "dlinear"):
        from dengue_ml.forecasting.neural import fit_neural

        weather = WEATHER_FEATURE_COLS if set(WEATHER_FEATURE_COLS) <= set(feature_cols) else ()
        model = fit_neural(name, panel, horizon, weather=weather, **options)
        return FittedCasesModel(name, horizon, model.features, model)
    if name in ("lightgbm", HYBRID):
        blend = options.pop("blend_with_naive", 0.7 if name == HYBRID else 0.35)
        options.setdefault("interruption_mode", "exclude")
        options.setdefault("n_jobs", 2)
        heads = fit_direct_horizon_models(
            panel, horizon=horizon, feature_cols=feature_cols, **options
        )
        return FittedCasesModel(name, horizon, feature_cols, heads, blend=blend)
    categories = tuple(sorted(panel.rdhs_code.unique()))
    heads = {}
    for h in range(1, horizon + 1):
        frame = direct_frame(panel, h).dropna(subset=[*feature_cols, "cases", "y_future"])
        if len(frame) < 20:
            raise ValueError(f"Need >= 20 rows for horizon={h}, got {len(frame)}")
        x = _matrix(frame, feature_cols, categories)
        y = frame.y_future.to_numpy(dtype=float) - frame.cases.to_numpy(dtype=float)
        heads[h] = _regressor(name, options).fit(x, y)
    return FittedCasesModel(name, horizon, feature_cols, heads, categories)


@dataclass(frozen=True)
class Recipe:
    """Legacy three-argument callable, bound exactly once per replay via fit()."""

    name: str
    options: dict[str, Any] = field(default_factory=dict)

    def fit(self, panel, horizon):
        return fit_cases_model(self.name, panel, horizon, **self.options)

    def __call__(self, feature_panel, origin_rows, horizon):
        return self.fit(feature_panel, horizon)(origin_rows, horizon)


def make_naive_predictor():
    return Recipe("naive")


def make_ridge_predictor(*, alpha=1.0, feature_cols=CASE_FEATURE_COLS):
    return Recipe("ridge", dict(alpha=alpha, feature_cols=feature_cols))


def make_lightgbm_predictor(**overrides):
    return Recipe("lightgbm", overrides)


def make_xgboost_predictor(**overrides):
    return Recipe("xgboost", overrides)


def make_catboost_predictor(**overrides):
    return Recipe("catboost", overrides)


def cases_only_zoo_predictors(
    *, members: tuple[str, ...] = CASES_MODELS, lgbm_overrides: dict[str, Any] | None = None,
) -> dict[str, Recipe]:
    unknown = set(members) - set(CASES_MODELS)
    if unknown:
        raise ValueError(f"Unknown zoo members: {sorted(unknown)}")
    return {name: Recipe(name, (lgbm_overrides or {}) if name == "lightgbm" else {})
            for name in members}
