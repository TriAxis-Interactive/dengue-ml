"""Citizen-photo habitat detection (ADR 003 / 005).

v0 ships an OpenAPI-shaped client + heuristic scorer so the ML↔backend loop
works before a trained CNN is ready. Replace `score_image_bytes` with a real
model when labeled data exists — keep the same CnnAnalysis payload.
"""

from .infer import DEFAULT_CNN_MODEL_VERSION, analyze_image_bytes, score_image_bytes
from .pipeline import process_pending_photos
from .publish import (
    CnnPublishError,
    fetch_pending_photos,
    publish_cnn_results,
)
from .train import generate_synthetic_labeled_set, train_classifier

__all__ = [
    "DEFAULT_CNN_MODEL_VERSION",
    "CnnPublishError",
    "analyze_image_bytes",
    "fetch_pending_photos",
    "generate_synthetic_labeled_set",
    "process_pending_photos",
    "publish_cnn_results",
    "score_image_bytes",
    "train_classifier",
]
