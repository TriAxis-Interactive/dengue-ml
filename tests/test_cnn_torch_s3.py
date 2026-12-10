"""Torch transfer trainer + S3 pending helpers."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from dengue_ml.cnn.s3 import parse_s3_ref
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
