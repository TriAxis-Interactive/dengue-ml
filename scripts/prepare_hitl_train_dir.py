"""Merge Commons bootstrap labels + citizen HITL into one ImageFolder for retrain.

Citizen reviews alone often stay below the torch retrain threshold (≥12). This
script seeds from ``data/sample/cnn_labeled`` (or ``--bootstrap-dir``) then
overlays citizen files so ops can always retrain when the merged set is large
enough. Citizen copies win on filename collisions.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

LABELS = ("breeding_likely", "breeding_unlikely", "uncertain")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _count_images(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    total = 0
    for label in LABELS:
        folder = root / label
        n = 0
        if folder.is_dir():
            n = sum(
                1
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        counts[label] = n
        total += n
    counts["total"] = total
    return counts


def _copy_tree_images(src: Path, dest: Path) -> int:
    copied = 0
    if not src.is_dir():
        return 0
    for label in LABELS:
        src_label = src / label
        if not src_label.is_dir():
            continue
        dest_label = dest / label
        dest_label.mkdir(parents=True, exist_ok=True)
        for path in src_label.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            shutil.copy2(path, dest_label / path.name)
            copied += 1
    return copied


def prepare_train_dir(
    *,
    bootstrap_dir: Path,
    citizen_dir: Path,
    out_dir: Path,
    clear: bool = True,
) -> dict:
    """Build merged ImageFolder; return counts + copy stats."""
    if clear and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for label in LABELS:
        (out_dir / label).mkdir(parents=True, exist_ok=True)

    from_bootstrap = _copy_tree_images(bootstrap_dir, out_dir)
    from_citizen = _copy_tree_images(citizen_dir, out_dir)
    counts = _count_images(out_dir)
    return {
        "ok": True,
        "outDir": str(out_dir).replace("\\", "/"),
        "bootstrapDir": str(bootstrap_dir).replace("\\", "/"),
        "citizenDir": str(citizen_dir).replace("\\", "/"),
        "copiedFromBootstrap": from_bootstrap,
        "copiedFromCitizen": from_citizen,
        "counts": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap-dir",
        type=Path,
        default=Path("data/sample/cnn_labeled"),
        help="Commons / HITL bootstrap ImageFolder",
    )
    parser.add_argument(
        "--citizen-dir",
        type=Path,
        default=Path("data/processed/cnn_labeled_hitl"),
        help="Citizen-reviewed ImageFolder from hitl_pull_reviews",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/cnn_train_merged"),
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Do not wipe out-dir before copy (default: clear)",
    )
    args = parser.parse_args(argv)

    result = prepare_train_dir(
        bootstrap_dir=args.bootstrap_dir,
        citizen_dir=args.citizen_dir,
        out_dir=args.out_dir,
        clear=not args.no_clear,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
