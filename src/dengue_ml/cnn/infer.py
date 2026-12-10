"""Image scoring for habitat likelihood.

Prefers a trained sklearn artifact from `train.py` when present; otherwise
falls back to the v0 color heuristic. Both emit OpenAPI CnnLabel values.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from dengue_ml.cnn.features import image_bytes_to_features

CNN_LABELS = (
    "breeding_likely",
    "breeding_unlikely",
    "uncertain",
    "invalid_image",
)

HEURISTIC_MODEL_VERSION = "cnn-heuristic-v0-2026.12.10"
TRAINED_MODEL_VERSION = "cnn-sklearn-v1-2026.12.10"
TORCH_MODEL_VERSION = "cnn-torch-v1-2026.12.10"
DEFAULT_CNN_MODEL_VERSION = TORCH_MODEL_VERSION
DEFAULT_MODEL_PATH = Path("models/cnn_sklearn_v1.joblib")
DEFAULT_TORCH_PATH = Path("models/cnn_torch_v1.pt")


@lru_cache(maxsize=2)
def _load_trained(model_path: str) -> dict[str, Any] | None:
    path = Path(model_path)
    if not path.is_file():
        return None
    import joblib

    return joblib.load(path)


def score_image_bytes_heuristic(image_bytes: bytes) -> tuple[str, float]:
    """v0 green/teal pixel heuristic."""
    if not image_bytes:
        return "invalid_image", 1.0
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((128, 128))
            pixels = list(rgb.get_flattened_data())
    except (UnidentifiedImageError, OSError):
        return "invalid_image", 1.0

    if not pixels:
        return "invalid_image", 1.0

    waterish = 0
    for r, g, b in pixels:
        if g > r + 15 and g > b - 10 and g > 40:
            waterish += 1
        elif b > r + 10 and g > r and b > 50:
            waterish += 1
    frac = waterish / len(pixels)

    if frac >= 0.28:
        return "breeding_likely", min(0.95, 0.55 + frac)
    if frac <= 0.08:
        return "breeding_unlikely", min(0.95, 0.55 + (0.08 - frac))
    conf = 0.35 + abs(frac - 0.18)
    return "uncertain", min(0.65, conf)


def score_image_bytes(
    image_bytes: bytes,
    *,
    model_path: str | Path | None = None,
    torch_model_path: str | Path | None = None,
) -> tuple[str, float, str]:
    """
    Return (label, confidence, scorer_id).

    Preference: torch transfer model → sklearn RGB-hist → color heuristic.
    """
    try:
        from dengue_ml.cnn.torch_model import score_image_bytes_torch

        torch_hit = score_image_bytes_torch(
            image_bytes,
            model_path=torch_model_path or DEFAULT_TORCH_PATH,
        )
        if torch_hit is not None:
            return torch_hit
    except ImportError:
        pass

    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    bundle = _load_trained(str(path))
    if bundle is None:
        label, conf = score_image_bytes_heuristic(image_bytes)
        return label, conf, "heuristic_v0"

    feats = image_bytes_to_features(image_bytes)
    if feats is None:
        return "invalid_image", 1.0, "sklearn_v1"

    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(feats.reshape(1, -1))[0]
    classes = list(pipe.classes_)
    idx = int(np.argmax(proba))
    return str(classes[idx]), float(proba[idx]), "sklearn_v1"


def analyze_image_bytes(
    report_id: str,
    image_bytes: bytes,
    *,
    model_version: str | None = None,
    analyzed_at: datetime | None = None,
    model_path: str | Path | None = None,
    torch_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build one OpenAPI CnnAnalysis object."""
    if analyzed_at is None:
        analyzed_at = datetime.now(timezone.utc)
    if analyzed_at.tzinfo is None:
        analyzed_at = analyzed_at.replace(tzinfo=timezone.utc)

    label, confidence, scorer = score_image_bytes(
        image_bytes,
        model_path=model_path,
        torch_model_path=torch_model_path,
    )
    if model_version is None:
        model_version = {
            "torch_v1": TORCH_MODEL_VERSION,
            "sklearn_v1": TRAINED_MODEL_VERSION,
        }.get(scorer, HEURISTIC_MODEL_VERSION)
    return {
        "reportId": report_id,
        "label": label,
        "confidence": round(float(confidence), 4),
        "modelVersion": model_version,
        "analyzedAt": analyzed_at.isoformat().replace("+00:00", "Z"),
        "extras": {"scorer": scorer},
    }
