"""Rolling-origin evaluation for case-count models (ADR 002)."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from dengue_ml.data.feature_engineering import build_case_feature_frame
from dengue_ml.forecasting.baselines import DEFAULT_SEASONALITY, add_baseline_forecasts
from dengue_ml.forecasting.train_lgbm import (
    CASE_FEATURE_COLS,
    fit_lgbm_on_cases,
    predict_lgbm_cases,
)
from dengue_ml.utils.metrics import mae, mase, rmse

BASELINE_PRED_COLS = {
    "naive": "pred_naive",
    "seasonal_naive": "pred_seasonal_naive",
}

SUPPORTED_MODELS = ("naive", "seasonal_naive", "lightgbm")


def _expanding_origins(
    n: int,
    *,
    min_train: int,
    horizon: int,
    step: int,
) -> list[int]:
    """
    Return training-end indices (exclusive) for expanding-window origins.

    For origin `t`, train is [0, t) and test is [t, t+horizon).
    """
    origins: list[int] = []
    t = min_train
    while t + horizon <= n:
        origins.append(t)
        t += step
    return origins


def _metric_row(
    *,
    unit: object,
    model: str,
    origin_date: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    horizon: int,
    n_train: int,
    y_true: pd.Series,
    y_pred: pd.Series,
    y_train: pd.Series,
    scale_seasonality: int,
) -> dict[str, object]:
    return {
        "rdhs_code": unit,
        "model": model,
        "origin_end_date": origin_date,
        "test_start_date": test_start,
        "test_end_date": test_end,
        "horizon": horizon,
        "n_train": n_train,
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mase": mase(y_true, y_pred, y_train, seasonality=scale_seasonality),
    }


def evaluate_case_models_rolling_origin(
    df: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    min_train: int = 104,
    horizon: int = 4,
    step: int = 4,
    seasonality: int = DEFAULT_SEASONALITY,
    models: Iterable[str] = SUPPORTED_MODELS,
    lgbm_params: dict | None = None,
) -> pd.DataFrame:
    """
    Expanding-window rolling-origin eval per RDHS series.

    Supports:
    - naive / seasonal_naive (shift baselines)
    - lightgbm (fit on lag/calendar features using only train rows)

    Returns one row per (rdhs_code, model, origin) with MAE/RMSE/MASE.
    """
    model_list = list(models)
    unknown = [m for m in model_list if m not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")

    need_features = "lightgbm" in model_list
    need_baselines = any(m in BASELINE_PRED_COLS for m in model_list)

    panel = df
    if need_features:
        panel = build_case_feature_frame(panel)
    if need_baselines:
        panel = add_baseline_forecasts(
            panel,
            group_col=group_col,
            value_col=value_col,
            seasonality=seasonality,
        )

    rows: list[dict[str, object]] = []
    lgbm_overrides = lgbm_params or {}

    for unit, g in panel.groupby(group_col, sort=True):
        g = g.sort_values("start_date", kind="mergesort").reset_index(drop=True)
        n = len(g)
        for origin in _expanding_origins(
            n, min_train=min_train, horizon=horizon, step=step
        ):
            train = g.iloc[:origin]
            test = g.iloc[origin : origin + horizon]
            y_train = train[value_col]
            y_true = test[value_col]
            origin_date = pd.Timestamp(g.iloc[origin - 1]["start_date"])
            test_start = pd.Timestamp(test.iloc[0]["start_date"])
            test_end = pd.Timestamp(test.iloc[-1]["start_date"])

            lgbm_pred: pd.Series | None = None
            if "lightgbm" in model_list:
                model = fit_lgbm_on_cases(
                    train,
                    feature_cols=CASE_FEATURE_COLS,
                    target_col=value_col,
                    **lgbm_overrides,
                )
                lgbm_pred = predict_lgbm_cases(
                    model, test, feature_cols=CASE_FEATURE_COLS
                )

            for model_name in model_list:
                if model_name in BASELINE_PRED_COLS:
                    y_pred = test[BASELINE_PRED_COLS[model_name]]
                    scale = 1 if model_name == "naive" else seasonality
                else:
                    assert lgbm_pred is not None
                    y_pred = lgbm_pred
                    scale = 1

                rows.append(
                    _metric_row(
                        unit=unit,
                        model=model_name,
                        origin_date=origin_date,
                        test_start=test_start,
                        test_end=test_end,
                        horizon=horizon,
                        n_train=origin,
                        y_true=y_true,
                        y_pred=y_pred,
                        y_train=y_train,
                        scale_seasonality=scale,
                    )
                )

    return pd.DataFrame(rows)


def evaluate_baselines_rolling_origin(
    df: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    min_train: int = 104,
    horizon: int = 4,
    step: int = 4,
    seasonality: int = DEFAULT_SEASONALITY,
    models: Iterable[str] = ("naive", "seasonal_naive"),
) -> pd.DataFrame:
    """Backward-compatible naïve-only rolling-origin eval."""
    return evaluate_case_models_rolling_origin(
        df,
        group_col=group_col,
        value_col=value_col,
        min_train=min_train,
        horizon=horizon,
        step=step,
        seasonality=seasonality,
        models=models,
    )


def summarize_baseline_metrics(origin_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE/RMSE/MASE across origins, per model (and overall)."""
    if origin_metrics.empty:
        return origin_metrics.copy()

    per_model = (
        origin_metrics.groupby("model", sort=True)[["mae", "rmse", "mase"]]
        .mean()
        .reset_index()
    )
    per_model.insert(0, "scope", "all_units")

    per_unit = (
        origin_metrics.groupby(["rdhs_code", "model"], sort=True)[["mae", "rmse", "mase"]]
        .mean()
        .reset_index()
    )
    per_unit.insert(0, "scope", "per_unit")
    return pd.concat([per_model, per_unit], ignore_index=True)


# Alias for broader model comparisons (includes LightGBM).
summarize_forecast_metrics = summarize_baseline_metrics


def point_forecasts_for_unit(
    df: pd.DataFrame,
    rdhs_code: str,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    min_train: int = 104,
    horizon: int = 4,
    seasonality: int = DEFAULT_SEASONALITY,
    origin_index: int | None = None,
    models: Iterable[str] = SUPPORTED_MODELS,
    lgbm_params: dict | None = None,
) -> pd.DataFrame:
    """
    Return actual vs predicted case counts for one RDHS unit and one origin.

    Each row is one forecast week in the horizon window:
    actual_cases plus pred_<model> columns (regression point forecasts).

    If origin_index is None, uses the last valid expanding-window origin
    (same rule as rolling-origin eval: min_train, horizon).
    """
    model_list = list(models)
    unknown = [m for m in model_list if m not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")

    unit_df = df.loc[df[group_col] == rdhs_code].copy()
    if unit_df.empty:
        raise ValueError(f"No rows for {group_col}={rdhs_code!r}")

    panel = build_case_feature_frame(unit_df)
    panel = add_baseline_forecasts(
        panel,
        group_col=group_col,
        value_col=value_col,
        seasonality=seasonality,
    )
    panel = panel.sort_values("start_date", kind="mergesort").reset_index(drop=True)
    n = len(panel)
    max_origin = n - horizon
    if max_origin < min_train:
        raise ValueError(
            f"Not enough history for point forecasts "
            f"(n={n}, min_train={min_train}, horizon={horizon})"
        )

    origin = max_origin if origin_index is None else origin_index
    if origin < min_train or origin > max_origin:
        raise ValueError(
            f"origin_index={origin} invalid for n={n}, "
            f"allowed [{min_train}, {max_origin}]"
        )

    train = panel.iloc[:origin]
    test = panel.iloc[origin : origin + horizon].copy()
    origin_end_date = pd.Timestamp(panel.iloc[origin - 1]["start_date"])

    out = pd.DataFrame(
        {
            "rdhs_code": test[group_col].to_numpy(),
            "district": test["district"].to_numpy(),
            "start_date": test["start_date"].to_numpy(),
            "end_date": test["end_date"].to_numpy(),
            "year": test["year"].to_numpy(),
            "week": test["week"].to_numpy(),
            "actual_cases": test[value_col].to_numpy(),
            "origin_end_date": origin_end_date,
            "horizon_step": range(1, len(test) + 1),
        }
    )

    if "naive" in model_list:
        out["pred_naive"] = test["pred_naive"].to_numpy()
    if "seasonal_naive" in model_list:
        out["pred_seasonal_naive"] = test["pred_seasonal_naive"].to_numpy()
    if "lightgbm" in model_list:
        model = fit_lgbm_on_cases(
            train,
            feature_cols=CASE_FEATURE_COLS,
            target_col=value_col,
            **(lgbm_params or {}),
        )
        out["pred_lightgbm"] = predict_lgbm_cases(
            model, test, feature_cols=CASE_FEATURE_COLS
        ).to_numpy()

    return out.reset_index(drop=True)
