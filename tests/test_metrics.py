"""Unit tests for forecast metrics (ADR 010 suite)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dengue_ml.utils.metrics import (
    mae,
    mse,
    r2,
    rmse,
    rmsle,
    walk_forward_metric_suite,
)


def test_mae_mse_rmse_known_values() -> None:
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])
    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0)
    assert mse(y_true, y_pred) == pytest.approx(4.0 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(4.0 / 3.0))


def test_rmsle_log1p_nonnegative() -> None:
    y_true = np.array([0.0, 3.0])
    y_pred = np.array([0.0, 8.0])
    expected = math.sqrt(
        ((math.log1p(0.0) - math.log1p(0.0)) ** 2 + (math.log1p(3.0) - math.log1p(8.0)) ** 2)
        / 2.0
    )
    assert rmsle(y_true, y_pred) == pytest.approx(expected)


def test_rmsle_drops_negatives() -> None:
    y_true = np.array([1.0, -1.0])
    y_pred = np.array([1.0, 2.0])
    assert rmsle(y_true, y_pred) == pytest.approx(0.0)


def test_r2_perfect_and_constant() -> None:
    y = np.array([2.0, 4.0, 6.0])
    assert r2(y, y) == pytest.approx(1.0)
    assert math.isnan(r2(np.array([5.0, 5.0]), np.array([5.0, 6.0])))
    assert r2(np.array([5.0, 5.0]), np.array([5.0, 5.0])) == pytest.approx(1.0)


def test_walk_forward_metric_suite_keys() -> None:
    suite = walk_forward_metric_suite([1.0, 2.0], [1.5, 2.5])
    assert set(suite) == {"mae", "mse", "rmse", "rmsle", "r2"}
    assert all(math.isfinite(v) for v in suite.values())


def test_empty_or_all_nan_returns_nan() -> None:
    assert math.isnan(mae([], []))
    assert math.isnan(mse([np.nan], [1.0]))
