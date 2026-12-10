"""Transfer-learning habitat classifier (MobileNetV3-Small)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

TRAINABLE_LABELS = ("breeding_likely", "breeding_unlikely", "uncertain")
IMAGE_SIZE = 224
TORCH_MODEL_VERSION = "cnn-torch-v1-2026.12.10"
DEFAULT_TORCH_PATH = Path("models/cnn_torch_v1.pt")

_TRAIN_TF = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)
_EVAL_TF = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def build_model(num_classes: int = 3) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def train_torch_classifier(
    data_dir: Path,
    *,
    model_path: Path = DEFAULT_TORCH_PATH,
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    full = ImageFolder(str(data_dir), transform=_TRAIN_TF)
    # Restrict to known labels; ImageFolder sorts class folder names.
    class_to_idx = {c: i for i, c in enumerate(TRAINABLE_LABELS)}
    if set(full.classes) != set(TRAINABLE_LABELS):
        missing = set(TRAINABLE_LABELS) - set(full.classes)
        raise ValueError(f"ImageFolder missing classes: {missing}")

    # Remap targets to TRAINABLE_LABELS order.
    samples = []
    targets = []
    for path, raw_y in full.samples:
        label = full.classes[raw_y]
        samples.append((path, class_to_idx[label]))
        targets.append(class_to_idx[label])

    n = len(samples)
    if n < 12:
        raise ValueError(f"need more images to train torch model, got {n}")

    idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_test = max(3, int(0.25 * n))
    test_idx = set(idx[:n_test])
    train_samples = [samples[i] for i in idx if i not in test_idx]
    test_samples = [samples[i] for i in idx if i in test_idx]

    class _ListDataset(torch.utils.data.Dataset):
        def __init__(self, items: list[tuple[str, int]], train: bool) -> None:
            self.items = items
            self.tf = _TRAIN_TF if train else _EVAL_TF

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, i: int):
            path, y = self.items[i]
            with Image.open(path) as im:
                x = self.tf(im.convert("RGB"))
            return x, y

    train_loader = DataLoader(
        _ListDataset(train_samples, True),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        _ListDataset(test_samples, False),
        batch_size=batch_size,
        shuffle=False,
    )

    model = build_model(len(TRAINABLE_LABELS)).to(device_t)
    # Freeze backbone early layers; fine-tune classifier + last block.
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier") or "features.11" in name
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
    )
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in train_loader:
            xb, yb = xb.to(device_t), yb.to(device_t)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device_t), yb.to(device_t)
            pred = model(xb).argmax(dim=1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
    accuracy = correct / max(total, 1)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": list(TRAINABLE_LABELS),
            "model_version": TORCH_MODEL_VERSION,
            "arch": "mobilenet_v3_small",
        },
        model_path,
    )
    return {
        "modelVersion": TORCH_MODEL_VERSION,
        "nTrain": len(train_samples),
        "nTest": len(test_samples),
        "accuracy": float(accuracy),
        "modelPath": str(model_path),
        "device": str(device_t),
    }


_bundle_cache: dict[str, Any] = {}


def load_torch_bundle(model_path: str | Path) -> dict[str, Any] | None:
    path = Path(model_path)
    key = str(path.resolve()) if path.exists() else str(path)
    if key in _bundle_cache:
        return _bundle_cache[key]
    if not path.is_file():
        return None
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(len(bundle["labels"]))
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    out = {"model": model, "labels": list(bundle["labels"]), "meta": bundle}
    _bundle_cache[key] = out
    return out


def score_image_bytes_torch(
    image_bytes: bytes,
    *,
    model_path: str | Path | None = None,
) -> tuple[str, float, str] | None:
    path = Path(model_path) if model_path else DEFAULT_TORCH_PATH
    bundle = load_torch_bundle(path)
    if bundle is None:
        return None
    try:
        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as im:
            tensor = _EVAL_TF(im.convert("RGB")).unsqueeze(0)
    except OSError:
        return "invalid_image", 1.0, "torch_v1"

    with torch.no_grad():
        logits = bundle["model"](tensor)
        proba = torch.softmax(logits, dim=1)[0]
        idx = int(torch.argmax(proba).item())
        label = str(bundle["labels"][idx])
        conf = float(proba[idx].item())
    return label, conf, "torch_v1"
