"""Tests for ActualsSource CSV adapter and train-cut guards (ADR 009 / 011)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dengue_ml.data.actuals_source import (
    DEFAULT_HOLDOUT_CASES_PATH,
    DEFAULT_TRAIN_CASES_PATH,
    TRAIN_CUT_WEEK,
    TRAIN_CUT_YEAR,
    CsvActualsSource,
    assert_at_most_epi_week,
    assert_in_epi_week_range,
    assert_no_holdout_leakage,
    filter_epi_week,
    filter_through_epi_week,
    load_train_cases_panel,
    max_epi_week,
)


def _mini_panel() -> pd.DataFrame:
    rows = [
        (2026, 36, "2026-09-05", "2026-09-11", "Colombo", "COL", 10),
        (2026, 37, "2026-09-12", "2026-09-18", "Colombo", "COL", 12),
        (2026, 38, "2026-09-19", "2026-09-25", "Colombo", "COL", 15),
        (2026, 36, "2026-09-05", "2026-09-11", "Gampaha", "GAM", 3),
        (2026, 37, "2026-09-12", "2026-09-18", "Gampaha", "GAM", 4),
        (2026, 38, "2026-09-19", "2026-09-25", "Gampaha", "GAM", 5),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "year",
            "week",
            "start_date",
            "end_date",
            "district",
            "rdhs_code",
            "cases",
        ],
    )


def test_filter_through_and_closed_week() -> None:
    panel = _mini_panel()
    through = filter_through_epi_week(panel, 2026, 37)
    assert set(through["week"].astype(int)) == {36, 37}
    closed = filter_epi_week(panel, 2026, 38)
    assert len(closed) == 2
    assert set(closed["rdhs_code"]) == {"COL", "GAM"}


def test_assert_at_most_epi_week() -> None:
    panel = _mini_panel()
    assert_at_most_epi_week(
        filter_through_epi_week(panel, 2026, 37),
        TRAIN_CUT_YEAR,
        TRAIN_CUT_WEEK,
    )
    with pytest.raises(ValueError, match="must be ≤"):
        assert_at_most_epi_week(panel, TRAIN_CUT_YEAR, TRAIN_CUT_WEEK)


def test_assert_no_holdout_leakage() -> None:
    panel = _mini_panel()
    train = filter_through_epi_week(panel, 2026, 37)
    holdout = filter_epi_week(panel, 2026, 38)
    assert_no_holdout_leakage(train, holdout)
    with pytest.raises(ValueError, match="leaks"):
        # Same keys in both frames (overlap), train still ≤ cut.
        assert_no_holdout_leakage(train, train.loc[train["week"] == 37].copy())


def test_assert_holdout_range() -> None:
    holdout = filter_epi_week(_mini_panel(), 2026, 38)
    assert_in_epi_week_range(
        holdout,
        min_year=2026,
        min_week=38,
        max_year=2026,
        max_week=51,
    )
    with pytest.raises(ValueError, match="expected within"):
        assert_in_epi_week_range(
            holdout,
            min_year=2026,
            min_week=40,
            max_year=2026,
            max_week=51,
        )


def test_csv_actuals_source_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "drop.csv"
    _mini_panel().to_csv(path, index=False)
    src = CsvActualsSource(path)
    assert len(src.load_panel()) == 6
    assert len(src.load_closed_week(2026, 37)) == 2
    assert src.load_through(2026, 36)["week"].max() == 36


def test_csv_actuals_source_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Actuals CSV not found"):
        CsvActualsSource(tmp_path / "missing.csv").load_panel()


def test_load_train_cases_panel_repo_cut() -> None:
    """Loader must filter the on-disk panel down to ≤2026w37."""
    if not DEFAULT_TRAIN_CASES_PATH.is_file():
        pytest.skip("weekly_cases_clean.csv not present")
    train = load_train_cases_panel(DEFAULT_TRAIN_CASES_PATH)
    assert_at_most_epi_week(train, TRAIN_CUT_YEAR, TRAIN_CUT_WEEK)
    assert max_epi_week(train) <= (TRAIN_CUT_YEAR, TRAIN_CUT_WEEK)
    assert DEFAULT_HOLDOUT_CASES_PATH.name == "weekly_cases_holdout_2026w38_49.csv"
