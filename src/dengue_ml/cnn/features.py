"""Color-histogram features for the trained sklearn CNN stand-in."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

FEATURE_DIM = 24  # 8 bins × RGB


def image_bytes_to_features(image_bytes: bytes) -> np.ndarray | None:
    """Return fixed-length feature vector, or None if undecodable."""
    if not image_bytes:
        return None
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((64, 64))
            arr = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError):
        return None
    if arr.size == 0:
        return None
    feats: list[float] = []
    for channel in range(3):
        hist, _ = np.histogram(arr[:, :, channel], bins=8, range=(0, 256), density=True)
        feats.extend(hist.tolist())
    return np.asarray(feats, dtype=np.float32)
