"""Training boundary for versioned forecast models. Inference never calls fit."""

from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd

from dengue_ml.forecasting.train_lgbm import (
    CASE_WEATHER_FEATURE_COLS,
    fit_direct_horizon_models,
)
from dengue_ml.forecasting.walk_forward import calendar_features

HYBRID = "hybrid_h1_naive"
MAX_LEAD = 8


@dataclass(frozen=True)
class Artifact:
    version: str
    kind: str
    cutoff: date
    fitted: Any


def train(version: str, kind: str, cases: pd.DataFrame, weather: pd.DataFrame | None) -> Artifact:
    """Only the explicit training command may create an artifact."""
    cutoff = cases.start_date.max().date()
    if kind == HYBRID:
        if weather is None:
            raise ValueError("hybrid training requires weather")
        panel = calendar_features(cases, weather)
        models = fit_direct_horizon_models(
            panel, horizon=MAX_LEAD, feature_cols=CASE_WEATHER_FEATURE_COLS,
            interruption_mode="exclude",
        )
    elif kind == "naive":
        models = None
    else:
        from dengue_ml.forecasting.zoo import fit_cases_model

        models = fit_cases_model(kind, calendar_features(cases), MAX_LEAD)
    return Artifact(version, kind, cutoff, models)
