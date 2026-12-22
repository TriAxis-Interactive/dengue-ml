"""Cases-only zoo predictor smoke tests (ADR 010)."""

from __future__ import annotations

import pytest

from dengue_ml.forecasting.zoo import cases_only_zoo_predictors, make_naive_predictor


def test_cases_only_zoo_includes_naive_ridge() -> None:
    preds = cases_only_zoo_predictors(members=("naive", "ridge"))
    assert set(preds) == {"naive", "ridge"}
    assert callable(preds["naive"])


def test_zoo_rejects_unknown_member() -> None:
    with pytest.raises(ValueError, match="Unknown zoo members"):
        cases_only_zoo_predictors(members=("naive", "tft"))


@pytest.mark.parametrize("member", ["xgboost", "catboost"])
def test_optional_boosters_import_or_skip(member: str) -> None:
    try:
        cases_only_zoo_predictors(members=(member,))
    except ImportError:
        pytest.skip(f"{member} not installed yet")


def test_naive_factory() -> None:
    fn = make_naive_predictor()
    origin = __import__("pandas").DataFrame({"rdhs_code": ["COL"], "cases": [3.0]})
    out = fn(origin, origin, 2)
    assert len(out) == 2
    assert list(out["y_pred"]) == [3.0, 3.0]
