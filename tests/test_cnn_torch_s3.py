"""Torch transfer trainer + S3 pending helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from dengue_ml.cnn.s3 import (
    fetch_job_image_bytes,
    normalize_photo_url,
    parse_s3_ref,
)
from dengue_ml.cnn.torch_model import train_torch_classifier
from dengue_ml.cnn.train import generate_synthetic_labeled_set


def test_parse_s3_ref_from_key_and_url(monkeypatch) -> None:
    monkeypatch.setenv("S3_BUCKET", "dengue-photos")
    assert parse_s3_ref({"s3Key": "reports/a/photo.jpg"}) == (
        "dengue-photos",
        "reports/a/photo.jpg",
    )
    assert parse_s3_ref(
        {"photoUrl": "s3://other-bucket/path/to.jpg"}
    ) == ("other-bucket", "path/to.jpg")
    assert parse_s3_ref({"photoUrl": "http://example/x.jpg"}) is None


def test_normalize_photo_url_rejects_nullish() -> None:
    assert normalize_photo_url({"photoUrl": None}) == ""
    assert normalize_photo_url({"photoUrl": "None"}) == ""
    assert normalize_photo_url({"photoUrl": "null"}) == ""
    assert normalize_photo_url({"photoUrl": "  "}) == ""
    assert normalize_photo_url({"photoUrl": "http://x/a.jpg"}) == "http://x/a.jpg"


def test_fetch_s3_failure_without_photo_url_skips_http(monkeypatch) -> None:
    monkeypatch.setenv("S3_BUCKET", "dengue-photos")

    def boom(bucket: str, key: str) -> bytes:
        raise RuntimeError("no credentials")

    monkeypatch.setattr("dengue_ml.cnn.s3.download_s3_bytes", boom)

    def http_get(url: str):
        raise AssertionError(f"HTTP fallback must not run for empty URL, got {url!r}")

    data, extras = fetch_job_image_bytes(
        {"s3Key": "reports/a/photo.jpg", "photoUrl": None},
        http_get=http_get,
    )
    assert data == b""
    assert extras["s3Error"]
    assert extras["downloadError"] == "missing_photo_url"
    assert extras["downloadStatus"] == 0


def test_fetch_http_fallback_only_with_real_url(monkeypatch) -> None:
    monkeypatch.setenv("S3_BUCKET", "dengue-photos")

    def boom(bucket: str, key: str) -> bytes:
        raise RuntimeError("s3 down")

    monkeypatch.setattr("dengue_ml.cnn.s3.download_s3_bytes", boom)

    def http_get(url: str):
        assert url == "http://images.test/a.jpg"
        return SimpleNamespace(status_code=200, content=b"img")

    data, extras = fetch_job_image_bytes(
        {"s3Key": "reports/a/photo.jpg", "photoUrl": "http://images.test/a.jpg"},
        http_get=http_get,
    )
    assert data == b"img"
    assert extras["storage"] == "http"
    assert "s3Error" in extras


def test_train_torch_on_synthetic(tmp_path: Path) -> None:
    data = tmp_path / "labeled"
    model = tmp_path / "model.pt"
    generate_synthetic_labeled_set(data, per_class=12)
    metrics = train_torch_classifier(
        data,
        model_path=model,
        epochs=2,
        batch_size=4,
    )
    assert model.is_file()
    assert metrics["nTrain"] + metrics["nTest"] == 36
    assert 0.0 <= metrics["accuracy"] <= 1.0
