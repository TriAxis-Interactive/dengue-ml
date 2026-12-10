"""Poll pending photos → score → POST CnnResultBatch."""

from __future__ import annotations

from typing import Any

import httpx

from dengue_ml.cnn.infer import DEFAULT_CNN_MODEL_VERSION, analyze_image_bytes
from dengue_ml.cnn.publish import (
    CnnPublishError,
    fetch_pending_photos,
    publish_cnn_results,
)
from dengue_ml.cnn.s3 import fetch_job_image_bytes, normalize_photo_url


def process_pending_photos(
    *,
    base_url: str | None = None,
    service_token: str | None = None,
    model_version: str = DEFAULT_CNN_MODEL_VERSION,
    page_size: int = 50,
    client: httpx.Client | None = None,
    download_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """
    Run one CNN batch cycle.

    Returns summary: {pending, analyzed, accepted, count, errors, storageCounts}.
    """
    pending = fetch_pending_photos(
        base_url=base_url,
        service_token=service_token,
        page_size=page_size,
        client=client,
    )
    jobs = pending.get("items") or []
    if not jobs:
        return {
            "pending": 0,
            "analyzed": 0,
            "accepted": True,
            "count": 0,
            "errors": [],
            "storageCounts": {},
        }

    owns_dl = download_client is None
    dl = download_client or httpx.Client(timeout=60.0)
    analyses: list[dict[str, Any]] = []
    errors: list[str] = []
    storage_counts: dict[str, int] = {}
    try:
        for job in jobs:
            report_id = str(job.get("reportId") or "").strip()
            photo_url = normalize_photo_url(job)
            has_s3 = bool(job.get("s3Key") or job.get("s3_key"))
            if not report_id or not (photo_url or has_s3):
                errors.append(f"skip invalid job: {job!r}")
                continue
            try:
                image_bytes, fetch_meta = fetch_job_image_bytes(
                    job, http_get=dl.get
                )
                storage = str(fetch_meta.get("storage", "http"))
                storage_counts[storage] = storage_counts.get(storage, 0) + 1
                if not image_bytes:
                    analysis = analyze_image_bytes(
                        report_id,
                        b"",
                        model_version=model_version,
                    )
                    analysis["label"] = "invalid_image"
                    analysis["confidence"] = 1.0
                    analysis["extras"] = {
                        "scorer": "download_failed",
                        **fetch_meta,
                    }
                    analyses.append(analysis)
                    continue
                analysis = analyze_image_bytes(
                    report_id,
                    image_bytes,
                    model_version=model_version,
                )
                extras = dict(analysis.get("extras") or {})
                extras.update(fetch_meta)
                analysis["extras"] = extras
                analyses.append(analysis)
            except Exception as exc:  # noqa: BLE001 — collect and continue batch
                errors.append(f"{report_id}: {exc}")
                analyses.append(
                    analyze_image_bytes(report_id, b"", model_version=model_version)
                )
    finally:
        if owns_dl:
            dl.close()

    if not analyses:
        raise CnnPublishError("no analyses produced from pending jobs")

    batch = {"modelVersion": model_version, "items": analyses}
    result = publish_cnn_results(
        batch,
        base_url=base_url,
        service_token=service_token,
        client=client,
    )
    return {
        "pending": len(jobs),
        "analyzed": len(analyses),
        "accepted": bool(result.get("accepted")),
        "count": int(result.get("count", 0)),
        "errors": errors,
        "modelVersion": model_version,
        "storageCounts": storage_counts,
    }
