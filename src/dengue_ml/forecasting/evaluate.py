"""Rolling-origin evaluation for case-count models (ADR 002)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from dengue_ml.data.feature_engineering import (
    build_case_feature_frame,
    build_case_weather_feature_frame,
)
from dengue_ml.forecasting.baselines import DEFAULT_SEASONALITY, add_baseline_forecasts
from dengue_ml.forecasting.regime import (
    DEFAULT_ABNORMAL_H1_BLEND,
    DEFAULT_DROP_RATIO,
    DEFAULT_LOOKBACK_WEEKS,
    DEFAULT_NORMAL_H1_BLEND,
    detect_unit_regime,
)
from dengue_ml.forecasting.train_lgbm import (
    CASE_FEATURE_COLS,
    CASE_WEATHER_FEATURE_COLS,
    fit_direct_horizon_models,
    predict_direct_horizon_cases,
)
from dengue_ml.utils.metrics import mae, mase, rmse

BASELINE_PRED_COLS = {
    "naive": "pred_naive",
    "seasonal_naive": "pred_seasonal_naive",
}

SUPPORTED_MODELS = (
    "naive",
    "seasonal_naive",
    "lightgbm",
    "hybrid_h1_naive",
    "regime_hybrid",
    "ets",
)


def _expanding_origins(
    n: int,
    *,
    min_train: int,
    horizon: int,
    step: int,
) -> list[int]:
    """Training-end indices (exclusive) for expanding-window origins on a date axis."""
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
    regime: str | None = None,
) -> dict[str, object]:
    y_t = pd.to_numeric(y_true, errors="coerce").astype(float).to_numpy()
    y_p = pd.to_numeric(y_pred, errors="coerce").astype(float).to_numpy()
    abs_err = np.abs(y_t - y_p)
    row: dict[str, object] = {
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
    if regime is not None:
        row["regime"] = regime
    for step, err in enumerate(abs_err, start=1):
        row[f"abs_err_h{step}"] = float(err) if np.isfinite(err) else np.nan
    return row


def _ets_forecast(
    y_train: pd.Series,
    *,
    horizon: int,
    seasonality: int = DEFAULT_SEASONALITY,
) -> np.ndarray:
    """
    Fast classical stats baseline: linear drift + seasonal-naïve blend.

    Avoids slow Holt-Winters optimization inside rolling-origin loops.
    """
    values = pd.to_numeric(y_train, errors="coerce").astype(float).to_numpy()
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.zeros(horizon, dtype=float)
    last = float(values[-1])
    if len(values) >= 2:
        drift = float(values[-1] - values[-2])
    else:
        drift = 0.0
    trend_fc = last + drift * np.arange(1, horizon + 1, dtype=float)

    if len(values) >= seasonality:
        seasonal_fc = np.asarray(
            [values[-(seasonality - h)] for h in range(horizon)],
            dtype=float,
        )
    else:
        seasonal_fc = np.full(horizon, last, dtype=float)

    fc = 0.5 * trend_fc + 0.5 * seasonal_fc
    return np.clip(fc, a_min=0.0, a_max=None)


def evaluate_case_models_rolling_origin(
    df: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    min_train: int = 104,
    horizon: int = 4,
    step: int = 4,
    seasonality: int = DEFAULT_SEASONALITY,
    models: Iterable[str] = ("naive", "seasonal_naive", "lightgbm"),
    lgbm_params: dict | None = None,
    blend_with_naive: float = 0.35,
    hybrid_h1_blend: float = DEFAULT_NORMAL_H1_BLEND,
    weather: pd.DataFrame | None = None,
    regime_lookback_weeks: int = DEFAULT_LOOKBACK_WEEKS,
    regime_drop_ratio: float = DEFAULT_DROP_RATIO,
    regime_abnormal_h1_blend: float = DEFAULT_ABNORMAL_H1_BLEND,
) -> pd.DataFrame:
    """
    Expanding-window rolling-origin eval on a shared calendar.

    - naive / seasonal_naive: shift baselines on each series
    - lightgbm: pooled direct multi-horizon Δcases models (ŷ = last + Δ)
    - hybrid_h1_naive: LightGBM for h=1, lag-1 naïve for h>=2
    - regime_hybrid: hybrid when normal; persistence-heavy h=1 when abnormal drop
    - ets: fast drift + seasonal-naïve blend
    - weather: optional weekly RDHS weather for leak-free lag covariates
    - Pass interruption_mode / interruption_weight via lgbm_params to
      exclude or down-weight COVID-era (2020–2022) training rows.
    """
    model_list = list(models)
    unknown = [m for m in model_list if m not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")

    need_lgbm = (
        "lightgbm" in model_list
        or "hybrid_h1_naive" in model_list
        or "regime_hybrid" in model_list
    )
    need_features = need_lgbm
    need_baselines = (
        any(m in BASELINE_PRED_COLS for m in model_list)
        or "hybrid_h1_naive" in model_list
        or "regime_hybrid" in model_list
    )
    feature_cols = (
        CASE_WEATHER_FEATURE_COLS if weather is not None else CASE_FEATURE_COLS
    )

    panel = df.copy()
    if need_features:
        if weather is not None:
            panel = build_case_weather_feature_frame(panel, weather)
        else:
            panel = build_case_feature_frame(panel)
    if need_baselines or "ets" in model_list or need_lgbm:
        panel = add_baseline_forecasts(
            panel,
            group_col=group_col,
            value_col=value_col,
            seasonality=seasonality,
        )

    panel = panel.sort_values([group_col, "start_date"], kind="mergesort").reset_index(
        drop=True
    )
    dates = pd.Index(sorted(panel["start_date"].dropna().unique()))
    origins = _expanding_origins(
        len(dates), min_train=min_train, horizon=horizon, step=step
    )

    rows: list[dict[str, object]] = []
    lgbm_overrides = dict(lgbm_params or {})
    lgbm_overrides.setdefault("feature_cols", feature_cols)
    # Promoted on feat/forecast-covid-interruption: exclude 2020–2022 training
    # rows (Talagala interruption strategies; beats ignore-COVID hybrid MAE).
    lgbm_overrides.setdefault("interruption_mode", "exclude")

    for origin in origins:
        cutoff = pd.Timestamp(dates[origin - 1])
        test_dates = [pd.Timestamp(d) for d in dates[origin : origin + horizon]]
        train = panel.loc[panel["start_date"] <= cutoff].copy()
        test = panel.loc[panel["start_date"].isin(test_dates)].copy()
        origin_rows = panel.loc[panel["start_date"] == cutoff].copy()

        lgbm_pred_map: dict[tuple[object, int], float] = {}
        hybrid_h1_map: dict[object, float] = {}
        hybrid_h1_abnormal_map: dict[object, float] = {}
        if need_lgbm:
            models_h = fit_direct_horizon_models(
                train,
                horizon=horizon,
                group_col=group_col,
                value_col=value_col,
                **lgbm_overrides,
            )
            if "lightgbm" in model_list:
                pred_long = predict_direct_horizon_cases(
                    models_h,
                    origin_rows,
                    horizon=horizon,
                    value_col=value_col,
                    blend_with_naive=blend_with_naive,
                    feature_cols=feature_cols,
                )
                for rec in pred_long.itertuples(index=False):
                    lgbm_pred_map[(rec.rdhs_code, int(rec.horizon_step))] = float(
                        rec.pred_lightgbm
                    )
            need_hybrid_maps = (
                "hybrid_h1_naive" in model_list or "regime_hybrid" in model_list
            )
            if need_hybrid_maps:
                pred_h1 = predict_direct_horizon_cases(
                    models_h,
                    origin_rows,
                    horizon=max(horizon, 1),
                    value_col=value_col,
                    blend_with_naive=hybrid_h1_blend,
                    feature_cols=feature_cols,
                )
                for rec in pred_h1.itertuples(index=False):
                    if int(rec.horizon_step) == 1:
                        hybrid_h1_map[rec.rdhs_code] = float(rec.pred_lightgbm)
            if "regime_hybrid" in model_list:
                pred_h1_abn = predict_direct_horizon_cases(
                    models_h,
                    origin_rows,
                    horizon=max(horizon, 1),
                    value_col=value_col,
                    blend_with_naive=regime_abnormal_h1_blend,
                    feature_cols=feature_cols,
                )
                for rec in pred_h1_abn.itertuples(index=False):
                    if int(rec.horizon_step) == 1:
                        hybrid_h1_abnormal_map[rec.rdhs_code] = float(
                            rec.pred_lightgbm
                        )

        for unit, g_test in test.groupby(group_col, sort=True):
            g_test = g_test.sort_values("start_date", kind="mergesort")
            g_train = train.loc[train[group_col] == unit].sort_values(
                "start_date", kind="mergesort"
            )
            y_train = g_train[value_col]
            y_true = g_test[value_col]
            if len(g_test) != horizon:
                # Incomplete horizon for this unit at this origin — skip.
                continue

            test_start = pd.Timestamp(g_test.iloc[0]["start_date"])
            test_end = pd.Timestamp(g_test.iloc[-1]["start_date"])
            unit_regime = detect_unit_regime(
                g_train,
                value_col=value_col,
                lookback_weeks=regime_lookback_weeks,
                drop_ratio=regime_drop_ratio,
            )

            ets_pred: np.ndarray | None = None
            if "ets" in model_list:
                ets_pred = _ets_forecast(
                    y_train, horizon=horizon, seasonality=seasonality
                )

            for model_name in model_list:
                row_regime: str | None = None
                if model_name in BASELINE_PRED_COLS:
                    y_pred = g_test[BASELINE_PRED_COLS[model_name]]
                    scale = 1 if model_name == "naive" else seasonality
                elif model_name == "lightgbm":
                    preds = [
                        lgbm_pred_map.get((unit, h), np.nan)
                        for h in range(1, horizon + 1)
                    ]
                    y_pred = pd.Series(preds, index=g_test.index)
                    scale = 1
                elif model_name == "hybrid_h1_naive":
                    naive_vals = g_test["pred_naive"].to_numpy(dtype=float)
                    preds = []
                    for h in range(1, horizon + 1):
                        if h == 1:
                            preds.append(hybrid_h1_map.get(unit, np.nan))
                        else:
                            preds.append(float(naive_vals[h - 1]))
                    y_pred = pd.Series(preds, index=g_test.index)
                    scale = 1
                elif model_name == "regime_hybrid":
                    row_regime = unit_regime
                    if unit_regime == "abnormal":
                        h1_pred = hybrid_h1_abnormal_map.get(unit, np.nan)
                    else:
                        h1_pred = hybrid_h1_map.get(unit, np.nan)
                    naive_vals = g_test["pred_naive"].to_numpy(dtype=float)
                    preds = []
                    for h in range(1, horizon + 1):
                        if h == 1:
                            preds.append(h1_pred)
                        else:
                            preds.append(float(naive_vals[h - 1]))
                    y_pred = pd.Series(preds, index=g_test.index)
                    scale = 1
                else:
                    assert ets_pred is not None
                    y_pred = pd.Series(ets_pred, index=g_test.index)
                    scale = seasonality

                rows.append(
                    _metric_row(
                        unit=unit,
                        model=model_name,
                        origin_date=cutoff,
                        test_start=test_start,
                        test_end=test_end,
                        horizon=horizon,
                        n_train=int((train[group_col] == unit).sum()),
                        y_true=y_true,
                        y_pred=y_pred,
                        y_train=y_train,
                        scale_seasonality=scale,
                        regime=row_regime,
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


summarize_forecast_metrics = summarize_baseline_metrics


def summarize_metrics_by_regime(origin_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean MAE/RMSE/MASE by model and detected regime (regime_hybrid rows)."""
    if origin_metrics.empty or "regime" not in origin_metrics.columns:
        return pd.DataFrame(
            columns=["scope", "model", "regime", "mae", "rmse", "mase", "n_blocks"]
        )
    subset = origin_metrics.dropna(subset=["regime"]).copy()
    if subset.empty:
        return pd.DataFrame(
            columns=["scope", "model", "regime", "mae", "rmse", "mase", "n_blocks"]
        )
    grouped = (
        subset.groupby(["model", "regime"], sort=True)
        .agg(mae=("mae", "mean"), rmse=("rmse", "mean"), mase=("mase", "mean"), n_blocks=("mae", "size"))
        .reset_index()
    )
    grouped.insert(0, "scope", "by_regime")
    return grouped


def horizon_step_errors(origin_metrics: pd.DataFrame) -> pd.DataFrame:
    """Long-form absolute errors by horizon step from abs_err_h* columns."""
    err_cols = [c for c in origin_metrics.columns if c.startswith("abs_err_h")]
    if not err_cols:
        raise ValueError("origin_metrics has no abs_err_h* columns")
    id_cols = [
        c
        for c in (
            "rdhs_code",
            "model",
            "origin_end_date",
            "test_start_date",
            "test_end_date",
            "horizon",
            "n_train",
        )
        if c in origin_metrics.columns
    ]
    long = origin_metrics.melt(
        id_vars=id_cols,
        value_vars=err_cols,
        var_name="err_col",
        value_name="abs_err",
    )
    long["horizon_step"] = (
        long["err_col"].str.replace("abs_err_h", "", regex=False).astype(int)
    )
    return long.drop(columns=["err_col"])


def summarize_metrics_by_horizon(origin_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error by model and horizon step."""
    long = horizon_step_errors(origin_metrics)
    out = (
        long.groupby(["model", "horizon_step"], sort=True)["abs_err"]
        .mean()
        .rename("mae")
        .reset_index()
    )
    return out


def high_volume_units(
    df: pd.DataFrame,
    *,
    group_col: str = "rdhs_code",
    value_col: str = "cases",
    quantile: float = 0.75,
) -> list[object]:
    """RDHS codes at/above the mean-cases quantile (default top quartile)."""
    means = (
        df.groupby(group_col, sort=True)[value_col]
        .mean()
        .sort_values(ascending=False)
    )
    threshold = float(means.quantile(quantile))
    return means.loc[means >= threshold].index.tolist()


def summarize_metrics_for_units(
    origin_metrics: pd.DataFrame,
    units: Iterable[object],
) -> pd.DataFrame:
    """Mean MAE/RMSE/MASE for a unit subset, plus horizon-step MAE."""
    unit_set = set(units)
    subset = origin_metrics.loc[origin_metrics["rdhs_code"].isin(unit_set)].copy()
    if subset.empty:
        return subset
    block = (
        subset.groupby("model", sort=True)[["mae", "rmse", "mase"]]
        .mean()
        .reset_index()
    )
    block.insert(0, "scope", "unit_subset_block")
    by_h = summarize_metrics_by_horizon(subset)
    by_h.insert(0, "scope", "unit_subset_horizon")
    return pd.concat([block, by_h], ignore_index=True)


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
    models: Iterable[str] = ("naive", "seasonal_naive", "lightgbm"),
    lgbm_params: dict | None = None,
    blend_with_naive: float = 0.35,
    hybrid_h1_blend: float = 0.7,
    weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Actual vs predicted case counts for one unit at one calendar origin."""
    model_list = list(models)
    unknown = [m for m in model_list if m not in SUPPORTED_MODELS]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}")

    feature_cols = (
        CASE_WEATHER_FEATURE_COLS if weather is not None else CASE_FEATURE_COLS
    )
    if weather is not None:
        panel = build_case_weather_feature_frame(df, weather)
    else:
        panel = build_case_feature_frame(df)
    panel = add_baseline_forecasts(
        panel,
        group_col=group_col,
        value_col=value_col,
        seasonality=seasonality,
    )
    dates = pd.Index(sorted(panel["start_date"].dropna().unique()))
    max_origin = len(dates) - horizon
    if max_origin < min_train:
        raise ValueError("Not enough history for point forecasts")
    origin = max_origin if origin_index is None else origin_index
    if origin < min_train or origin > max_origin:
        raise ValueError(
            f"origin_index={origin} invalid; allowed [{min_train}, {max_origin}]"
        )

    cutoff = pd.Timestamp(dates[origin - 1])
    test_dates = [pd.Timestamp(d) for d in dates[origin : origin + horizon]]
    train = panel.loc[panel["start_date"] <= cutoff].copy()
    test = panel.loc[
        (panel[group_col] == rdhs_code) & (panel["start_date"].isin(test_dates))
    ].sort_values("start_date")
    origin_rows = panel.loc[panel["start_date"] == cutoff].copy()
    if test.empty:
        raise ValueError(f"No test rows for {rdhs_code!r} at latest origin")

    out = pd.DataFrame(
        {
            "rdhs_code": test[group_col].to_numpy(),
            "district": test["district"].to_numpy(),
            "start_date": test["start_date"].to_numpy(),
            "end_date": test["end_date"].to_numpy(),
            "year": test["year"].to_numpy(),
            "week": test["week"].to_numpy(),
            "actual_cases": test[value_col].to_numpy(),
            "origin_end_date": cutoff,
            "horizon_step": range(1, len(test) + 1),
        }
    )

    if "naive" in model_list:
        out["pred_naive"] = test["pred_naive"].to_numpy()
    if "seasonal_naive" in model_list:
        out["pred_seasonal_naive"] = test["pred_seasonal_naive"].to_numpy()

    need_lgbm = "lightgbm" in model_list or "hybrid_h1_naive" in model_list
    models_h = None
    if need_lgbm:
        lgbm_overrides = dict(lgbm_params or {})
        lgbm_overrides.setdefault("feature_cols", feature_cols)
        lgbm_overrides.setdefault("interruption_mode", "exclude")
        models_h = fit_direct_horizon_models(
            train,
            horizon=horizon,
            group_col=group_col,
            value_col=value_col,
            **lgbm_overrides,
        )

    if "lightgbm" in model_list:
        assert models_h is not None
        pred_long = predict_direct_horizon_cases(
            models_h,
            origin_rows,
            horizon=horizon,
            value_col=value_col,
            blend_with_naive=blend_with_naive,
            feature_cols=feature_cols,
        )
        unit_pred = pred_long.loc[
            pred_long["rdhs_code"] == rdhs_code, ["horizon_step", "pred_lightgbm"]
        ].drop_duplicates(subset=["horizon_step"], keep="last")
        # Align by horizon_step (not DataFrame index / row position after sort).
        out["pred_lightgbm"] = out["horizon_step"].map(
            unit_pred.set_index("horizon_step")["pred_lightgbm"]
        )
    if "hybrid_h1_naive" in model_list:
        assert models_h is not None
        pred_h1 = predict_direct_horizon_cases(
            models_h,
            origin_rows,
            horizon=max(horizon, 1),
            value_col=value_col,
            blend_with_naive=hybrid_h1_blend,
            feature_cols=feature_cols,
        )
        unit_h1 = pred_h1.loc[
            (pred_h1["rdhs_code"] == rdhs_code) & (pred_h1["horizon_step"] == 1),
            "pred_lightgbm",
        ]
        h1_val = float(unit_h1.iloc[-1]) if not unit_h1.empty else float("nan")
        naive_vals = test["pred_naive"].to_numpy(dtype=float)
        hybrid = []
        for h in range(1, len(test) + 1):
            if h == 1:
                hybrid.append(h1_val)
            else:
                hybrid.append(float(naive_vals[h - 1]))
        out["pred_hybrid_h1_naive"] = hybrid
    if "ets" in model_list:
        y_train = train.loc[train[group_col] == rdhs_code, value_col]
        out["pred_ets"] = _ets_forecast(
            y_train, horizon=len(test), seasonality=seasonality
        )

    return out.reset_index(drop=True)
