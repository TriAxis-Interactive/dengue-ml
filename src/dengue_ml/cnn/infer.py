"""Image scoring for habitat likelihood (v0 heuristic).

Not a trained CNN. Produces OpenAPI CnnLabel values so the pipeline can be
wired end-to-end. Swap this module for a torch/onnx model later without
changing publish shapes.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

from PIL import Image, UnidentifiedImageError

# OpenAPI CnnLabel
CNN_LABELS = (
    "breeding_likely",
    "breeding_unlikely",
    "uncertain",
    "invalid_image",
)

DEFAULT_CNN_MODEL_VERSION = "cnn-heuristic-v0-2026.12.10"


def score_image_bytes(image_bytes: bytes) -> tuple[str, float]:
    """
    Return (label, confidence) from raw image bytes.

    Heuristic: fraction of “green/cyan water-like” pixels. High → breeding_likely;
    low → breeding_unlikely; mid → uncertain; unreadable → invalid_image.
    """
    if not image_bytes:
        return "invalid_image", 1.0
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = im.convert("RGB")
            # Downsample for speed
            rgb.thumbnail((128, 128))
            pixels = list(rgb.get_flattened_data())
    except (UnidentifiedImageError, OSError):
        return "invalid_image", 1.0

    if not pixels:
        return "invalid_image", 1.0

    waterish = 0
    for r, g, b in pixels:
        # Green-dominant or teal standing-water-ish
        if g > r + 15 and g > b - 10 and g > 40:
            waterish += 1
        elif b > r + 10 and g > r and b > 50:
            waterish += 1
    frac = waterish / len(pixels)

    if frac >= 0.28:
        return "breeding_likely", min(0.95, 0.55 + frac)
    if frac <= 0.08:
        return "breeding_unlikely", min(0.95, 0.55 + (0.08 - frac))
    # Ambiguous mid band
    conf = 0.35 + abs(frac - 0.18)
    return "uncertain", min(0.65, conf)


def analyze_image_bytes(
    report_id: str,
    image_bytes: bytes,
    *,
    model_version: str = DEFAULT_CNN_MODEL_VERSION,
    analyzed_at: datetime | None = None,
) -> dict[str, Any]:
    """Build one OpenAPI CnnAnalysis object."""
    if analyzed_at is None:
        analyzed_at = datetime.now(timezone.utc)
    if analyzed_at.tzinfo is None:
        analyzed_at = analyzed_at.replace(tzinfo=timezone.utc)
    label, confidence = score_image_bytes(image_bytes)
    return {
        "reportId": report_id,
        "label": label,
        "confidence": round(float(confidence), 4),
        "modelVersion": model_version,
        "analyzedAt": analyzed_at.isoformat().replace("+00:00", "Z"),
        "extras": {"scorer": "heuristic_v0"},
    }
