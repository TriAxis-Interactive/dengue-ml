"""HITL export pull → ImageFolder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import httpx


def _load_pull():
    path = Path(__file__).resolve().parents[1] / "scripts" / "hitl_pull_reviews.py"
    spec = importlib.util.spec_from_file_location("hitl_pull_reviews", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_pull_reviews_writes_images(tmp_path: Path, monkeypatch) -> None:
    mod = _load_pull()
    monkeypatch.setenv("BACKEND_API_BASE_URL", "http://test/v1")
    monkeypatch.setenv("SERVICE_TOKEN", "tok")

    report_id = "11111111-1111-1111-1111-111111111111"

    def handler(request: httpx.Request) -> httpx.Response:
        if "/cnn-reviews/export" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "reportId": report_id,
                            "correctedLabel": "breeding_likely",
                            "action": "relabel",
                            "reviewer": "phi",
                            "reviewedAt": "2026-12-10T00:00:00Z",
                            "photoUrl": "http://images.test/a.jpg",
                        }
                    ],
                    "pagination": {"page": 1, "pageSize": 200, "total": 1},
                },
            )
        if "images.test" in str(request.url):
            return httpx.Response(200, content=b"fakepng", headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def _client(**kwargs):
        kwargs["transport"] = transport
        return real_client(**kwargs)

    monkeypatch.setattr(mod.httpx, "Client", _client)

    out = tmp_path / "labeled"
    reviews = tmp_path / "reviews.jsonl"
    summary = mod.pull_reviews(out_dir=out, reviews_jsonl=reviews)
    assert summary["written"] == 1
    assert (out / "breeding_likely" / f"{report_id}.jpg").is_file()
    assert "citizen_report" in reviews.read_text(encoding="utf-8")
