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

    Returns summary: {pending, analyzed, accepted, count, errors}.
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
        }

    owns_dl = download_client is None
    dl = download_client or httpx.Client(timeout=60.0)
    analyses: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        for job in jobs:
            report_id = str(job.get("reportId", ""))
            photo_url = str(job.get("photoUrl", ""))
            if not report_id or not photo_url:
                errors.append(f"skip invalid job: {job!r}")
                continue
            try:
                img_resp = dl.get(photo_url)
                if img_resp.status_code != 200:
                    analyses.append(
                        analyze_image_bytes(
                            report_id,
                            b"",
                            model_version=model_version,
                        )
                    )
                    analyses[-1]["label"] = "invalid_image"
                    analyses[-1]["confidence"] = 1.0
                    analyses[-1]["extras"] = {
                        "scorer": "heuristic_v0",
                        "downloadStatus": img_resp.status_code,
                    }
                    continue
                analyses.append(
                    analyze_image_bytes(
                        report_id,
                        img_resp.content,
                        model_version=model_version,
                    )
                )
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
    }
