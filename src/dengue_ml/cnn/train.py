"""Train a labeled-image classifier (sklearn) for habitat labels.

Expected layout (ImageFolder-style)::

    data/sample/cnn_labeled/
      breeding_likely/*.png
      breeding_unlikely/*.png
      uncertain/*.png

invalid_image is produced by the scorer when decode fails — not trained.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dengue_ml.cnn.features import image_bytes_to_features
from dengue_ml.cnn.infer import TRAINED_MODEL_VERSION

TRAINABLE_LABELS = ("breeding_likely", "breeding_unlikely", "uncertain")
DEFAULT_DATA_DIR = Path("data/sample/cnn_labeled")
DEFAULT_MODEL_PATH = Path("models/cnn_sklearn_v1.joblib")
DEFAULT_METRICS_PATH = Path("data/sample/cnn_sklearn_v1_metrics.json")


def generate_synthetic_labeled_set(
    root: Path,
    *,
    per_class: int = 24,
    seed: int = 42,
) -> Path:
    """Create a tiny labeled PNG set for smoke training (tracked sample)."""
    rng = np.random.default_rng(seed)
    recipes = {
        "breeding_likely": (20, 160, 40),
        "breeding_unlikely": (120, 120, 120),
        "uncertain": (80, 100, 90),
    }
    for label, base in recipes.items():
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            noise = rng.integers(-25, 26, size=3)
            color = tuple(int(np.clip(base[j] + noise[j], 0, 255)) for j in range(3))
            Image.new("RGB", (48, 48), color).save(folder / f"{label}_{i:03d}.png")
    return root


def load_labeled_dataset(root: Path) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[str] = []
    for label in TRAINABLE_LABELS:
        folder = root / label
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            feats = image_bytes_to_features(path.read_bytes())
            if feats is None:
                continue
            xs.append(feats)
            ys.append(label)
    if not xs:
        raise FileNotFoundError(f"no labeled images under {root}")
    return np.stack(xs), np.asarray(ys)


def train_classifier(
    data_dir: Path,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path | None = DEFAULT_METRICS_PATH,
    seed: int = 42,
) -> dict:
    x, y = load_labeled_dataset(data_dir)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=seed,
        stratify=y,
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_test)
    report = classification_report(y_test, pred, output_dict=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "labels": list(TRAINABLE_LABELS),
            "model_version": TRAINED_MODEL_VERSION,
            "feature": "rgb_hist_8bin",
        },
        model_path,
    )
    metrics = {
        "modelVersion": TRAINED_MODEL_VERSION,
        "nTrain": int(len(y_train)),
        "nTest": int(len(y_test)),
        "accuracy": float(report["accuracy"]),
        "report": report,
        "modelPath": str(model_path),
    }
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train habitat image classifier")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument(
        "--backend",
        choices=("sklearn", "torch"),
        default="sklearn",
        help="sklearn RGB-hist (default) or MobileNetV3 transfer model",
    )
    parser.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Write synthetic labeled PNGs into --data-dir before training",
    )
    parser.add_argument("--per-class", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args(argv)

    if args.generate_synthetic:
        generate_synthetic_labeled_set(args.data_dir, per_class=args.per_class)
        print(f"wrote synthetic labels under {args.data_dir}")

    if args.backend == "torch":
        from dengue_ml.cnn.torch_model import DEFAULT_TORCH_PATH, train_torch_classifier

        torch_out = (
            args.model_out
            if args.model_out.suffix in {".pt", ".pth"}
            else DEFAULT_TORCH_PATH
        )
        metrics_path = (
            Path("data/sample/cnn_torch_v1_metrics.json")
            if args.metrics_out == DEFAULT_METRICS_PATH
            else args.metrics_out
        )
        metrics = train_torch_classifier(
            args.data_dir,
            model_path=torch_out,
            epochs=args.epochs,
        )
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        return 0

    metrics = train_classifier(
        args.data_dir,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
