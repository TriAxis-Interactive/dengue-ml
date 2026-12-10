"""Tests for ForecastBatch POST publisher (ADR 003)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from dengue_ml.forecasting.publish import (
    PublishError,
    load_forecast_batch,
    publish_forecast_batch,
    resolve_publish_config,
)

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "forecast_batch_sample.json"


def _mini_batch() -> dict:
    return {
        "modelVersion": "forecast-hybrid-h1-covidexcl-2026.12.10",
        "generatedAt": "2026-12-10T06:55:41.642638Z",
        "items": [
            {
                "districtCode": "COL",
                "horizonDays": 7,
                "riskLevel": "moderate",
                "predictedIncidence": 10.0,
                "modelVersion": "forecast-hybrid-h1-covidexcl-2026.12.10",
                "generatedAt": "2026-12-10T06:55:41.642638Z",
            }
        ],
    }


def test_load_forecast_batch_sample() -> None:
    batch = load_forecast_batch(SAMPLE)
    assert batch["modelVersion"]
    assert len(batch["items"]) >= 1


def test_resolve_publish_config_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BACKEND_API_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.delenv("SERVICE_TOKEN", raising=False)
    with pytest.raises(PublishError, match="SERVICE_TOKEN"):
        resolve_publish_config()


def test_publish_forecast_batch_posts_accepted() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(202, json={"accepted": True, "count": 1})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    result = publish_forecast_batch(
        _mini_batch(),
        base_url="http://localhost:8000/v1",
        service_token="test-token",
        client=client,
    )
    assert result == {"accepted": True, "count": 1}
    assert seen["url"] == "http://localhost:8000/v1/internal/ml/forecasts"
    assert seen["auth"] == "Bearer test-token"
    assert seen["body"]["items"][0]["districtCode"] == "COL"


def test_publish_forecast_batch_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"code": "unauthorized", "message": "nope"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(PublishError, match="401"):
        publish_forecast_batch(
            _mini_batch(),
            base_url="http://localhost:8000/v1",
            service_token="bad",
            client=client,
        )
