"""Train sklearn habitat classifier on synthetic labels and score with it."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from dengue_ml.cnn.infer import analyze_image_bytes, score_image_bytes
from dengue_ml.cnn.train import generate_synthetic_labeled_set, train_classifier


def _png(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), color).save(buf, format="PNG")
    return buf.getvalue()


def test_train_and_infer(tmp_path: Path) -> None:
    data = tmp_path / "labeled"
    model = tmp_path / "model.joblib"
    missing_torch = tmp_path / "missing.pt"
    generate_synthetic_labeled_set(data, per_class=16)
    metrics = train_classifier(data, model_path=model, metrics_path=None)
    assert metrics["accuracy"] >= 0.8
    assert model.is_file()

    label, conf, scorer = score_image_bytes(
        _png((20, 160, 40)),
        model_path=model,
        torch_model_path=missing_torch,
    )
    assert scorer == "sklearn_v1"
    assert label == "breeding_likely"
    assert conf > 0.3

    out = analyze_image_bytes(
        "11111111-1111-1111-1111-111111111111",
        _png((120, 120, 120)),
        model_path=model,
        torch_model_path=missing_torch,
    )
    assert out["extras"]["scorer"] == "sklearn_v1"
    assert out["label"] in {
        "breeding_likely",
        "breeding_unlikely",
        "uncertain",
        "invalid_image",
    }
