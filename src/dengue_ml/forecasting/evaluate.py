"""Rolling-origin evaluation for case-count baselines (ADR 002)."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from dengue_ml.forecasting.baselines import DEFAULT_SEASONALITY, add_baseline_forecasts
from dengue_ml.utils.metrics import mae, mase, rmse

BASELINE_PRED_COLS = {
    "naive": "pred_naive",
    "seasonal_naive": "pred_seasonal_naive",
}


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
    """
    Expanding-window rolling-origin eval per RDHS series.

    Predictions use only past values (shift-based naïve / seasonal naïve).
    Returns one row per (rdhs_code, model, origin) with MAE/RMSE/MASE on the
    horizon window.
    """
    model_list = list(models)
    unknown = [m for m in model_list if m not in BASELINE_PRED_COLS]
    if unknown:
        raise ValueError(f"Unknown baseline models: {unknown}")

    panel = add_baseline_forecasts(
        df,
        group_col=group_col,
        value_col=value_col,
        seasonality=seasonality,
    )

    rows: list[dict[str, object]] = []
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

            for model in model_list:
                pred_col = BASELINE_PRED_COLS[model]
                y_pred = test[pred_col]
                scale_seasonality = 1 if model == "naive" else seasonality
                rows.append(
                    {
                        "rdhs_code": unit,
                        "model": model,
                        "origin_end_date": origin_date,
                        "test_start_date": test_start,
                        "test_end_date": test_end,
                        "horizon": horizon,
                        "n_train": origin,
                        "mae": mae(y_true, y_pred),
                        "rmse": rmse(y_true, y_pred),
                        "mase": mase(
                            y_true,
                            y_pred,
                            y_train,
                            seasonality=scale_seasonality,
                        ),
                    }
                )

    return pd.DataFrame(rows)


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
