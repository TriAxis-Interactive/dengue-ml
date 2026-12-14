"""Weekly case actuals ingest and train-cut helpers (ADR 009 / 011).

v1 source is a CSV drop (same schema family as ``weekly_cases_clean.csv``).
Live HTTP scrape is a later adapter behind :class:`ActualsSource`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from dengue_ml.data.feature_engineering import load_processed_weekly_cases

WEEKLY_CASES_REQUIRED_COLS = frozenset(
    {"year", "week", "start_date", "end_date", "district", "rdhs_code", "cases"}
)

# ADR 009 fixed train cut (inclusive).
TRAIN_CUT_YEAR = 2026
TRAIN_CUT_WEEK = 37

# Default artifact paths (holdout filename was an open item — locked here as the
# repo convention until amended).
DEFAULT_TRAIN_CASES_PATH = Path("data/processed/weekly_cases_clean.csv")
DEFAULT_HOLDOUT_CASES_PATH = Path(
    "data/processed/weekly_cases_holdout_2026w38_51.csv"
)
DEFAULT_ACTUALS_DROP_PATH = Path("data/raw/actuals/weekly_cases_drop.csv")


def epi_week_key(year: int, week: int) -> tuple[int, int]:
    """Comparable (year, week) key for ISO-style epi weeks used in the panel."""
    y = int(year)
    w = int(week)
    if w < 1 or w > 53:
        raise ValueError(f"week must be in 1..53, got {w}")
    return y, w


def assert_weekly_cases_schema(frame: pd.DataFrame) -> None:
    missing = sorted(WEEKLY_CASES_REQUIRED_COLS - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")


def max_epi_week(frame: pd.DataFrame) -> tuple[int, int]:
    assert_weekly_cases_schema(frame)
    if frame.empty:
        raise ValueError("Cannot compute max epi week on an empty panel")
    idx = frame[["year", "week"]].astype(int).apply(tuple, axis=1)
    return max(idx)


def min_epi_week(frame: pd.DataFrame) -> tuple[int, int]:
    assert_weekly_cases_schema(frame)
    if frame.empty:
        raise ValueError("Cannot compute min epi week on an empty panel")
    idx = frame[["year", "week"]].astype(int).apply(tuple, axis=1)
    return min(idx)


def filter_through_epi_week(
    frame: pd.DataFrame,
    year: int,
    week: int,
) -> pd.DataFrame:
    """Keep rows with (year, week) ≤ the given closed epi week."""
    assert_weekly_cases_schema(frame)
    cut = epi_week_key(year, week)
    keys = frame[["year", "week"]].astype(int).apply(
        lambda r: epi_week_key(int(r["year"]), int(r["week"])),
        axis=1,
    )
    out = frame.loc[keys.map(lambda k: k <= cut)].copy()
    return out.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(
        drop=True
    )


def filter_epi_week(frame: pd.DataFrame, year: int, week: int) -> pd.DataFrame:
    """Keep only the single closed epi week (production arrival rule)."""
    assert_weekly_cases_schema(frame)
    y, w = epi_week_key(year, week)
    out = frame.loc[
        (frame["year"].astype(int) == y) & (frame["week"].astype(int) == w)
    ].copy()
    return out.sort_values(["rdhs_code", "start_date"], kind="mergesort").reset_index(
        drop=True
    )


def assert_at_most_epi_week(
    frame: pd.DataFrame,
    year: int = TRAIN_CUT_YEAR,
    week: int = TRAIN_CUT_WEEK,
    *,
    label: str = "panel",
) -> None:
    """Raise if any row is after the inclusive cut (train leakage guard)."""
    if frame.empty:
        return
    observed = max_epi_week(frame)
    cut = epi_week_key(year, week)
    if observed > cut:
        raise ValueError(
            f"{label} extends to {observed[0]}w{observed[1]:02d}, "
            f"but must be ≤ {cut[0]}w{cut[1]:02d}"
        )


def assert_in_epi_week_range(
    frame: pd.DataFrame,
    *,
    min_year: int,
    min_week: int,
    max_year: int,
    max_week: int,
    label: str = "panel",
) -> None:
    """Raise if any row falls outside the inclusive [min, max] epi range."""
    if frame.empty:
        raise ValueError(f"{label} is empty")
    lo = epi_week_key(min_year, min_week)
    hi = epi_week_key(max_year, max_week)
    observed_min = min_epi_week(frame)
    observed_max = max_epi_week(frame)
    if observed_min < lo or observed_max > hi:
        raise ValueError(
            f"{label} spans {observed_min[0]}w{observed_min[1]:02d}–"
            f"{observed_max[0]}w{observed_max[1]:02d}, "
            f"expected within {lo[0]}w{lo[1]:02d}–{hi[0]}w{hi[1]:02d}"
        )


def assert_no_holdout_leakage(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    train_cut_year: int = TRAIN_CUT_YEAR,
    train_cut_week: int = TRAIN_CUT_WEEK,
) -> None:
    """
    Ensure train respects the cut and does not share (rdhs_code, year, week)
    keys with holdout.
    """
    assert_at_most_epi_week(
        train,
        train_cut_year,
        train_cut_week,
        label="train panel",
    )
    if holdout.empty:
        return
    train_keys = set(
        zip(
            train["rdhs_code"].astype(str),
            train["year"].astype(int),
            train["week"].astype(int),
            strict=True,
        )
    )
    hold_keys = set(
        zip(
            holdout["rdhs_code"].astype(str),
            holdout["year"].astype(int),
            holdout["week"].astype(int),
            strict=True,
        )
    )
    overlap = train_keys & hold_keys
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Holdout leaks into train for {len(overlap)} keys; e.g. {sample}"
        )


def load_train_cases_panel(
    path: str | Path = DEFAULT_TRAIN_CASES_PATH,
    *,
    cut_year: int = TRAIN_CUT_YEAR,
    cut_week: int = TRAIN_CUT_WEEK,
) -> pd.DataFrame:
    """
    Load a weekly cases CSV and keep only rows ≤ the ADR 009 train cut.

    The on-disk panel may extend past the cut (e.g. full history through later
    2026 weeks). Callers must use this filtered frame for training — never the
    raw uncut panel — so holdout weeks cannot leak into features.
    """
    frame = load_processed_weekly_cases(path)
    train = filter_through_epi_week(frame, cut_year, cut_week)
    assert_at_most_epi_week(train, cut_year, cut_week, label=f"train from {path}")
    return train


def extract_holdout_cases_panel(
    path: str | Path,
    *,
    min_year: int = 2026,
    min_week: int = 38,
    max_year: int = 2026,
    max_week: int = 51,
) -> pd.DataFrame:
    """Slice holdout weeks from a full panel and assert the expected range."""
    frame = load_processed_weekly_cases(path)
    lo = epi_week_key(min_year, min_week)
    hi = epi_week_key(max_year, max_week)
    keys = frame[["year", "week"]].astype(int).apply(
        lambda r: epi_week_key(int(r["year"]), int(r["week"])),
        axis=1,
    )
    holdout = frame.loc[keys.map(lambda k: lo <= k <= hi)].copy()
    holdout = holdout.sort_values(
        ["rdhs_code", "start_date"], kind="mergesort"
    ).reset_index(drop=True)
    assert_in_epi_week_range(
        holdout,
        min_year=min_year,
        min_week=min_week,
        max_year=max_year,
        max_week=max_week,
        label=f"holdout from {path}",
    )
    return holdout


@runtime_checkable
class ActualsSource(Protocol):
    """Pluggable weekly actuals (ADR 011)."""

    def load_panel(self) -> pd.DataFrame:
        """Full panel available from this source (sorted)."""
        ...

    def load_closed_week(self, year: int, week: int) -> pd.DataFrame:
        """Actuals for the single epi week that just closed."""
        ...

    def load_through(self, year: int, week: int) -> pd.DataFrame:
        """Actuals with (year, week) ≤ the given closed week."""
        ...


class CsvActualsSource:
    """
    v1 ActualsSource: read a schema-compatible weekly cases CSV.

    Used for production weekly drops and for the walk-forward holdout CSV.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_panel(self) -> pd.DataFrame:
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Actuals CSV not found: {self.path}. "
                "Place a weekly_cases_clean-schema file there, or pass another path."
            )
        return load_processed_weekly_cases(self.path)

    def load_closed_week(self, year: int, week: int) -> pd.DataFrame:
        return filter_epi_week(self.load_panel(), year, week)

    def load_through(self, year: int, week: int) -> pd.DataFrame:
        return filter_through_epi_week(self.load_panel(), year, week)
