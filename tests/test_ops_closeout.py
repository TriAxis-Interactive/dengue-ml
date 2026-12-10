"""Ops closeout helpers: env check, HITL merge, neighbor lags, intervals."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dengue_ml.data.feature_engineering import (
    add_case_lags,
    add_neighbor_case_lags,
    build_neighbor_map,
    load_rdhs_centroids,
)
from dengue_ml.forecasting.export import simple_confidence_band


ROOT = Path(__file__).resolve().parents[1]


def test_check_prod_env_reports_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "check_prod_env", ROOT / "scripts" / "check_prod_env.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    monkeypatch.delenv("BACKEND_API_BASE_URL", raising=False)
    monkeypatch.delenv("SERVICE_TOKEN", raising=False)
    problems = mod.check_env(strict=False)
    assert any("BACKEND_API_BASE_URL" in p for p in problems)
    assert any("SERVICE_TOKEN" in p for p in problems)

    monkeypatch.setenv("BACKEND_API_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("SERVICE_TOKEN", "change-me-ml-service")
    assert mod.check_env(strict=False) == []
    assert any("placeholder" in p for p in mod.check_env(strict=True))


def test_prepare_hitl_train_dir_merges(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_hitl_train_dir",
        ROOT / "scripts" / "prepare_hitl_train_dir.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    boot = tmp_path / "boot"
    citizen = tmp_path / "citizen"
    out = tmp_path / "merged"
    for label in ("breeding_likely", "breeding_unlikely", "uncertain"):
        (boot / label).mkdir(parents=True)
        (citizen / label).mkdir(parents=True)
    (boot / "breeding_likely" / "a.jpg").write_bytes(b"boot")
    (boot / "breeding_unlikely" / "b.jpg").write_bytes(b"boot")
    (citizen / "breeding_likely" / "a.jpg").write_bytes(b"citizen")
    (citizen / "uncertain" / "c.png").write_bytes(b"c")

    result = mod.prepare_train_dir(
        bootstrap_dir=boot, citizen_dir=citizen, out_dir=out
    )
    assert result["ok"]
    assert result["counts"]["total"] == 3
    assert (out / "breeding_likely" / "a.jpg").read_bytes() == b"citizen"
    assert (out / "uncertain" / "c.png").is_file()


def test_neighbor_map_and_lags(tmp_path: Path) -> None:
    centroids = load_rdhs_centroids()
    neighbors = build_neighbor_map(centroids, k=3)
    assert "COL" in neighbors
    assert "COL" not in neighbors["COL"]
    assert len(neighbors["COL"]) == 3

    tiny_csv = tmp_path / "centroids.csv"
    tiny_csv.write_text(
        "rdhs_code,name,latitude,longitude,note\n"
        "COL,Colombo,6.9271,79.8612,t\n"
        "GAM,Gampaha,7.0917,80.0000,t\n",
        encoding="utf-8",
    )

    rows = []
    for code, base in (("COL", 10.0), ("GAM", 20.0)):
        for w in range(1, 6):
            rows.append(
                {
                    "rdhs_code": code,
                    "year": 2024,
                    "week": w,
                    "start_date": pd.Timestamp("2024-01-01") + pd.Timedelta(weeks=w - 1),
                    "end_date": pd.Timestamp("2024-01-07") + pd.Timedelta(weeks=w - 1),
                    "district": code,
                    "cases": base + w,
                }
            )
    df = pd.DataFrame(rows)
    df = add_case_lags(df, lags=(1, 2))
    out = add_neighbor_case_lags(df, k=1, lags=(1,), centroids_path=tiny_csv)
    col_w3 = out[(out["rdhs_code"] == "COL") & (out["week"] == 3)].iloc[0]
    gam_lag1 = out[(out["rdhs_code"] == "GAM") & (out["week"] == 3)].iloc[0][
        "cases_lag_1"
    ]
    assert col_w3["neighbor_cases_lag_1"] == pytest.approx(float(gam_lag1))


def test_confidence_band_widens_with_horizon() -> None:
    history = pd.Series(np.linspace(10, 40, 40) + np.array([0, 5] * 20))
    lo1, hi1 = simple_confidence_band(30.0, history, horizon_week=1)
    lo4, hi4 = simple_confidence_band(30.0, history, horizon_week=4)
    assert hi1 - lo1 < hi4 - lo4
    assert lo1 >= 0.0
