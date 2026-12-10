"""Tests for CNN heuristic + pending/results client."""

from __future__ import annotations

import io
import json

import httpx
import pytest
from PIL import Image

from dengue_ml.cnn.infer import analyze_image_bytes, score_image_bytes
from dengue_ml.cnn.pipeline import process_pending_photos
from dengue_ml.cnn.publish import fetch_pending_photos, publish_cnn_results


def _png_bytes(*, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _force_heuristic(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "dengue_ml.cnn.infer.DEFAULT_MODEL_PATH",
        tmp_path / "missing.joblib",
    )
    monkeypatch.setattr(
        "dengue_ml.cnn.infer.DEFAULT_TORCH_PATH",
        tmp_path / "missing.pt",
    )
    from dengue_ml.cnn.infer import _load_trained

    _load_trained.cache_clear()


def test_score_green_image_likely(tmp_path, monkeypatch) -> None:
    _force_heuristic(tmp_path, monkeypatch)
    label, conf, scorer = score_image_bytes(_png_bytes(color=(20, 160, 40)))
    assert scorer == "heuristic_v0"
    assert label == "breeding_likely"
    assert conf > 0.5


def test_score_gray_image_unlikely(tmp_path, monkeypatch) -> None:
    _force_heuristic(tmp_path, monkeypatch)
    label, conf, scorer = score_image_bytes(_png_bytes(color=(120, 120, 120)))
    assert scorer == "heuristic_v0"
    assert label == "breeding_unlikely"
    assert conf > 0.5


def test_score_invalid_bytes(tmp_path, monkeypatch) -> None:
    _force_heuristic(tmp_path, monkeypatch)
    label, conf, scorer = score_image_bytes(b"not-an-image")
    assert scorer == "heuristic_v0"
    assert label == "invalid_image"
    assert conf == 1.0


def test_analyze_image_bytes_shape() -> None:
    out = analyze_image_bytes(
        "11111111-1111-1111-1111-111111111111",
        _png_bytes(color=(20, 160, 40)),
    )
    assert out["reportId"].startswith("1111")
    assert out["label"] in {
        "breeding_likely",
        "breeding_unlikely",
        "uncertain",
        "invalid_image",
    }
    assert 0 <= out["confidence"] <= 1
    assert "modelVersion" in out
    assert "analyzedAt" in out


def test_fetch_pending_and_publish(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "tok")
    monkeypatch.setenv("BACKEND_API_BASE_URL", "http://test/v1")
    _force_heuristic(tmp_path, monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/photos/pending" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "reportId": "11111111-1111-1111-1111-111111111111",
                            "photoUrl": "http://images.test/a.png",
                            "createdAt": "2026-12-10T00:00:00Z",
                        }
                    ],
                    "pagination": {"page": 1, "pageSize": 50, "total": 1},
                },
            )
        if request.method == "GET" and "images.test" in str(request.url):
            return httpx.Response(200, content=_png_bytes(color=(20, 180, 50)))
        if request.method == "POST" and "/cnn-results" in str(request.url):
            body = json.loads(request.content.decode("utf-8"))
            assert body["items"][0]["label"] == "breeding_likely"
            return httpx.Response(202, json={"accepted": True, "count": 1})
        return httpx.Response(404, json={"code": "not_found", "message": str(request.url)})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    pending = fetch_pending_photos(client=client)
    assert len(pending["items"]) == 1
    summary = process_pending_photos(client=client, download_client=client)
    assert summary["accepted"] is True
    assert summary["count"] == 1
    assert summary["analyzed"] == 1


def test_process_pending_skips_null_photo_url_without_s3(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from dengue_ml.cnn.publish import CnnPublishError

    monkeypatch.setenv("SERVICE_TOKEN", "tok")
    monkeypatch.setenv("BACKEND_API_BASE_URL", "http://test/v1")
    _force_heuristic(tmp_path, monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and "/photos/pending" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "reportId": "11111111-1111-1111-1111-111111111111",
                            "photoUrl": None,
                            "createdAt": "2026-12-10T00:00:00Z",
                        }
                    ],
                    "pagination": {"page": 1, "pageSize": 50, "total": 1},
                },
            )
        if request.method == "POST" and "/cnn-results" in str(request.url):
            raise AssertionError("should not publish when all jobs are skipped")
        return httpx.Response(404, json={"code": "not_found", "message": str(request.url)})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(CnnPublishError, match="no analyses"):
        process_pending_photos(client=client, download_client=client)


def test_publish_cnn_results_auth_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "secret")
    monkeypatch.setenv("BACKEND_API_BASE_URL", "http://test/v1")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization", "")
        return httpx.Response(202, json={"accepted": True, "count": 1})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    publish_cnn_results(
        {
            "modelVersion": "cnn-heuristic-v0-2026.12.10",
            "items": [
                {
                    "reportId": "11111111-1111-1111-1111-111111111111",
                    "label": "uncertain",
                    "confidence": 0.4,
                    "modelVersion": "cnn-heuristic-v0-2026.12.10",
                    "analyzedAt": "2026-12-10T00:00:00Z",
                }
            ],
        },
        client=client,
    )
    assert seen["auth"] == "Bearer secret"
