"""Pull citizen HITL CNN reviews from backend and materialize ImageFolder + JSONL.

GET /internal/ml/cnn-reviews/export → download photos → data/processed/cnn_labeled_hitl/
and append dengue-ml JSONL compatible with hitl_apply_reviews.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from dengue_ml.forecasting.publish import resolve_publish_config

LABELS = ("breeding_likely", "breeding_unlikely", "uncertain", "invalid_image")


def pull_reviews(
    *,
    out_dir: Path,
    reviews_jsonl: Path,
    base_url: str | None = None,
    service_token: str | None = None,
    page_size: int = 200,
) -> dict:
    url, token = resolve_publish_config(base_url=base_url, service_token=service_token)
    export_url = f"{url.rstrip('/')}/internal/ml/cnn-reviews/export"
    headers = {"Authorization": f"Bearer {token}"}

    for label in LABELS:
        if label == "invalid_image":
            continue
        (out_dir / label).mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    lines: list[str] = []

    with httpx.Client(timeout=60.0) as client:
        page = 1
        while True:
            resp = client.get(
                export_url,
                headers=headers,
                params={"page": page, "pageSize": page_size},
            )
            resp.raise_for_status()
            payload = resp.json()
            items = payload.get("items") or []
            if not items:
                break
            for item in items:
                action = (item.get("action") or "relabel").lower()
                label = item.get("correctedLabel") or item.get("corrected_label")
                report_id = str(item.get("reportId") or item.get("report_id") or "")
                photo_url = item.get("photoUrl") or item.get("photo_url") or ""
                if action == "drop" or label not in LABELS or label == "invalid_image":
                    skipped += 1
                    continue
                if not report_id or not photo_url:
                    skipped += 1
                    continue
                img = client.get(str(photo_url))
                if img.status_code != 200 or not img.content:
                    skipped += 1
                    continue
                ext = ".jpg"
                ctype = (img.headers.get("content-type") or "").lower()
                if "png" in ctype:
                    ext = ".png"
                rel = f"{label}/{report_id}{ext}"
                dest = out_dir / rel
                dest.write_bytes(img.content)
                row = {
                    "path": rel.replace("\\", "/"),
                    "label": label,
                    "action": "keep",
                    "source": "citizen_report",
                    "reportId": report_id,
                    "reviewer": item.get("reviewer") or "authority",
                    "notes": item.get("notes") or "",
                }
                lines.append(json.dumps(row, ensure_ascii=False))
                written += 1
            total = int((payload.get("pagination") or {}).get("total") or 0)
            if page * page_size >= total:
                break
            page += 1

    reviews_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if lines:
        existing = (
            reviews_jsonl.read_text(encoding="utf-8") if reviews_jsonl.is_file() else ""
        )
        mode_content = (existing.rstrip() + "\n" if existing.strip() else "") + "\n".join(
            lines
        ) + "\n"
        reviews_jsonl.write_text(mode_content, encoding="utf-8")

    return {"written": written, "skipped": skipped, "outDir": str(out_dir), "reviews": str(reviews_jsonl)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/cnn_labeled_hitl"))
    parser.add_argument(
        "--reviews-jsonl",
        type=Path,
        default=Path("data/processed/cnn_hitl_reviews_citizen.jsonl"),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--service-token", default=None)
    args = parser.parse_args(argv)
    summary = pull_reviews(
        out_dir=args.out_dir,
        reviews_jsonl=args.reviews_jsonl,
        base_url=args.base_url,
        service_token=args.service_token,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
