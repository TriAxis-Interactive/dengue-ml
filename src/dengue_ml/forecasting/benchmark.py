"""Frozen W37 development benchmark and reporting-delay replay for 2026 W38–50."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from dengue_ml.data.feature_engineering import load_processed_weekly_cases, load_processed_weekly_weather
from dengue_ml.data.actuals_source import VALIDATION_WEEKS
from dengue_ml.data.preprocessing import RDHS_CODE_MAP
from .walk_forward import run_cases_only_walk_forward
from .zoo import CASES_MODELS, HYBRID, Recipe, cases_only_zoo_predictors

WINDOW = (pd.Timestamp("2026-09-14"), pd.Timestamp("2026-12-07"))
WEEKS, UNITS, HORIZON = len(VALIDATION_WEEKS), 26, 4
CODES = tuple(RDHS_CODE_MAP.values())


def _history(frame: pd.DataFrame) -> pd.DataFrame:
    if "source" not in frame:
        frame = frame.assign(source="wer")
    if not frame.source.fillna("").eq("wer").all():
        raise ValueError("history must contain the local training panel only")
    return frame.copy()


def _actuals(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.assign(source="ndcu")
    if "source" not in frame or not frame.source.fillna("").eq("ndcu").all():
        raise ValueError("actuals must contain NDCU suspected cases only")
    return frame.copy()


def _primary(scored: pd.DataFrame, pending: pd.DataFrame, members: tuple[str, ...]) -> pd.DataFrame:
    h1 = scored.loc[scored.horizon_step.eq(1)].copy()
    rows = []
    naive = h1.loc[h1.model.eq("naive")]
    naive_mae = float(naive.absolute_error.mean()) if len(naive) else float("nan")
    expected = WEEKS * UNITS
    for name in members:
        group = h1.loc[h1.model.eq(name)]
        weeks = group.target_date.nunique() if len(group) else 0
        weekly = group.groupby("target_date").absolute_error.mean() if len(group) else pd.Series(dtype=float)
        complete = (
            len(group) == expected
            and weeks == WEEKS
            and group.rdhs_code.nunique() == UNITS
            and not pending.loc[pending.model.eq(name) & pending.horizon_step.eq(1)].shape[0]
        )
        mae = float(group.absolute_error.mean()) if len(group) else float("nan")
        rows.append({
            "model": name,
            "n_scored": int(len(group)),
            "n_weeks": int(weeks),
            "coverage": float(len(group) / expected),
            "mae": mae,
            "weekly_mae_sd": float(weekly.std(ddof=0)) if len(weekly) else float("nan"),
            "beats_naive": bool(complete and name != "naive" and mae < naive_mae),
            "winner": False,
        })
    out = pd.DataFrame(rows)
    eligible = out.loc[out.beats_naive]
    if len(eligible) and out.coverage.eq(1).all():
        winner = eligible.sort_values(["mae", "model"]).iloc[0].model
        out.loc[out.model.eq(winner), "winner"] = True
    return out


def run_benchmark(
    history: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    members: tuple[str, ...] = CASES_MODELS,
    weather: pd.DataFrame | None = None,
    deadline: bool = False,
) -> dict[str, pd.DataFrame]:
    """Score complete or partial NDCU weeks without claiming a winner on missing data."""
    history, actuals = _history(history), _actuals(actuals)
    holdout = actuals.loc[actuals.start_date.between(*WINDOW)].copy()
    if deadline and not holdout.empty:
        # NDCU pages do not publish a release timestamp.
        holdout = holdout.assign(available_at=pd.NaT)
    recipes = cases_only_zoo_predictors(members=members)
    if weather is not None:
        recipes[HYBRID] = Recipe(HYBRID)
    result = run_cases_only_walk_forward(
        history.loc[history.start_date <= "2026-09-07"],
        holdout,
        predictors=recipes,
        horizon=HORIZON,
        first_target=WINDOW[0],
        last_target=WINDOW[1],
        deadline=deadline,
        weather=weather,
    )
    names = (*members, HYBRID) if weather is not None else members
    result["primary"] = _primary(result["scored"], result["pending"], names)
    cases_win = bool(result["primary"].winner.any())
    result["weather_ablation"] = pd.DataFrame()
    if weather is not None and cases_win:
        winner = result["primary"].loc[result["primary"].winner, "model"].iloc[0]
        weather_member = winner if winner != "naive" else "lightgbm"
        extra = run_cases_only_walk_forward(
            history.loc[history.start_date <= "2026-09-07"],
            holdout,
            predictors={f"{weather_member}_weather": Recipe(weather_member), HYBRID: Recipe(HYBRID)},
            horizon=HORIZON,
            first_target=WINDOW[0],
            last_target=WINDOW[1],
            deadline=deadline,
            weather=weather,
        )
        result["weather_ablation"] = extra["model_summary"]
    result["complete"] = pd.DataFrame([{
        "weeks_expected": WEEKS,
        "rows_expected": WEEKS * UNITS,
        "rows_present": int(holdout.drop_duplicates(["rdhs_code", "start_date"]).shape[0]),
        "complete": bool(result["primary"].coverage.eq(1).all()),
        "deadline": deadline,
    }])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/processed/wer_history.csv"))
    parser.add_argument("--actuals", type=Path, default=Path("data/processed/ndcu_actuals.csv"))
    parser.add_argument("--weather", type=Path, default=Path("data/processed/weekly_weather.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/benchmark"))
    parser.add_argument("--deadline", action="store_true")
    parser.add_argument("--members", nargs="+", default=list(CASES_MODELS))
    args = parser.parse_args(argv)
    history = load_processed_weekly_cases(args.history)
    actuals = load_processed_weekly_cases(args.actuals)
    weather = load_processed_weekly_weather(args.weather) if args.weather.exists() else None
    result = run_benchmark(history, actuals, members=tuple(args.members), weather=weather, deadline=args.deadline)
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in args.out.glob("*.csv"):
        stale.unlink()
    for name, frame in result.items():
        if isinstance(frame, pd.DataFrame) and not frame.empty:
            frame.to_csv(args.out / f"{name}.csv", index=False)
    status = result["complete"].iloc[0].to_dict()
    status["winner"] = (
        result["primary"].loc[result["primary"].winner, "model"].iloc[0]
        if result["primary"].winner.any() else None
    )
    print(json.dumps(status, default=str, indent=2))
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
