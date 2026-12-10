"""Apply HITL review decisions onto cnn_labeled ImageFolder layout.

Reviews JSONL lines::

    {"path": "breeding_likely/foo.jpg", "label": "breeding_likely", "action": "keep"}
    {"path": "uncertain/bar.jpg", "label": "breeding_unlikely", "action": "relabel"}
    {"path": "breeding_likely/baz.jpg", "action": "drop"}

Citizen-report reviews (future backend export) use the same schema with
``source: citizen_report`` and ``reportId``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

LABELS = ("breeding_likely", "breeding_unlikely", "uncertain")


def load_reviews(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


def apply_reviews(
    *,
    data_dir: Path,
    reviews_path: Path,
    out_dir: Path | None = None,
) -> dict:
    """Rewrite ImageFolder from reviews; default in-place via out_dir=data_dir."""
    reviews = load_reviews(reviews_path)
    dest = out_dir or data_dir
    staging = dest.parent / f".{dest.name}_hitl_staging"
    if staging.exists():
        shutil.rmtree(staging)
    for label in LABELS:
        (staging / label).mkdir(parents=True, exist_ok=True)

    kept: list[dict] = []
    counters = {label: 0 for label in LABELS}
    dropped = 0

    for row in reviews:
        action = (row.get("action") or "keep").lower()
        src_rel = row.get("path") or ""
        src = data_dir / src_rel
        if action == "drop":
            dropped += 1
            continue
        label = row.get("label")
        if label not in LABELS:
            raise ValueError(f"bad label in review: {row!r}")
        if not src.is_file():
            raise FileNotFoundError(src)
        idx = counters[label]
        ext = src.suffix.lower() or ".jpg"
        name = f"{label}_{idx:03d}{ext}"
        shutil.copy2(src, staging / label / name)
        counters[label] = idx + 1
        kept.append(
            {
                "path": f"{label}/{name}",
                "label": label,
                "source": row.get("source", "hitl_review"),
                "reportId": row.get("reportId"),
                "priorPath": src_rel,
                "notes": row.get("notes", ""),
                "reviewer": row.get("reviewer", "authority"),
            }
        )

    if dest.exists() and dest.resolve() != staging.resolve():
        # Replace label folders only; keep README if present.
        for label in LABELS:
            target = dest / label
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(staging / label), str(target))
        shutil.rmtree(staging, ignore_errors=True)
    else:
        staging.rename(dest)

    manifest = {
        "source": "hitl_reviewed",
        "labeling": "hitl_reviewed",
        "note": (
            "Labels confirmed/corrected by HITL review JSONL. "
            "Citizen-report reviews supersede Commons bootstrap when present."
        ),
        "reviewsPath": str(reviews_path).replace("\\", "/"),
        "counts": counters,
        "dropped": dropped,
        "images": kept,
    }
    (dest / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (dest / "README.md").write_text(
        "\n".join(
            [
                "# cnn_labeled (HITL-reviewed)",
                "",
                "ImageFolder after human-in-the-loop review (ADR 005).",
                "",
                "Apply reviews:",
                "",
                "```bash",
                "uv run python scripts/hitl_apply_reviews.py \\",
                "  --data-dir data/sample/cnn_labeled \\",
                "  --reviews data/sample/cnn_hitl_reviews.jsonl",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return manifest


def seed_reviews_from_manifest(
    manifest_path: Path,
    out_path: Path,
    *,
    reviewer: str = "bootstrap_curator",
) -> int:
    """Write keep-reviews for every image currently in MANIFEST (first HITL pass)."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    lines: list[str] = []
    for img in data.get("images", []):
        row = {
            "path": img["path"],
            "label": img["label"],
            "action": "keep",
            "source": "commons_bootstrap_hitl",
            "reviewer": reviewer,
            "notes": f"confirmed category map ({img.get('query', '')})",
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/sample/cnn_labeled"))
    parser.add_argument(
        "--reviews",
        type=Path,
        default=Path("data/sample/cnn_hitl_reviews.jsonl"),
    )
    parser.add_argument(
        "--seed-from-manifest",
        action="store_true",
        help="Write --reviews from current MANIFEST (all keep) then exit",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.seed_from_manifest:
        n = seed_reviews_from_manifest(args.data_dir / "MANIFEST.json", args.reviews)
        print(json.dumps({"seeded": n, "reviews": str(args.reviews)}))
        return 0

    payload = apply_reviews(
        data_dir=args.data_dir,
        reviews_path=args.reviews,
        out_dir=args.out_dir,
    )
    print(json.dumps({"counts": payload["counts"], "dropped": payload["dropped"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
