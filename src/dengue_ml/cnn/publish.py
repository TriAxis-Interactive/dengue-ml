"""HTTP client for internal CNN endpoints (OpenAPI v0.1.0)."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from dengue_ml.forecasting.publish import DEFAULT_BASE_URL, resolve_publish_config

PENDING_PATH = "/internal/ml/photos/pending"
RESULTS_PATH = "/internal/ml/cnn-results"


class CnnPublishError(RuntimeError):
    """Raised when pending fetch or result submit fails."""


def fetch_pending_photos(
    *,
    base_url: str | None = None,
    service_token: str | None = None,
    page: int = 1,
    page_size: int = 50,
    client: httpx.Client | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """GET PendingPhotoListResponse."""
    url_base, token = resolve_publish_config(
        base_url=base_url, service_token=service_token
    )
    # resolve_publish_config requires token; reuse SERVICE_TOKEN
    url = (
        f"{url_base}{PENDING_PATH}"
        f"?page={page}&pageSize={page_size}"
    )
    headers = {"Authorization": f"Bearer {token}"}
    owns = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        response = http.get(url, headers=headers)
    finally:
        if owns:
            http.close()
    if response.status_code != 200:
        raise CnnPublishError(
            f"pending photos HTTP {response.status_code}: {response.text}"
        )
    payload = response.json()
    if not isinstance(payload, dict) or "items" not in payload:
        raise CnnPublishError("invalid PendingPhotoListResponse")
    return payload


def publish_cnn_results(
    batch: dict[str, Any],
    *,
    base_url: str | None = None,
    service_token: str | None = None,
    client: httpx.Client | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """POST CnnResultBatch → AcceptedResponse."""
    url_base, token = resolve_publish_config(
        base_url=base_url, service_token=service_token
    )
    url = f"{url_base}{RESULTS_PATH}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    owns = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        response = http.post(url, json=batch, headers=headers)
    finally:
        if owns:
            http.close()
    if response.status_code != 202:
        detail = response.text
        try:
            detail = json.dumps(response.json())
        except Exception:
            pass
        raise CnnPublishError(f"cnn-results HTTP {response.status_code}: {detail}")
    payload = response.json()
    if not isinstance(payload, dict):
        raise CnnPublishError("invalid AcceptedResponse")
    return payload


def load_service_env() -> tuple[str, str]:
    """Expose base URL + token for CLIs (optional dotenv via OS env only)."""
    return resolve_publish_config(
        base_url=os.environ.get("BACKEND_API_BASE_URL"),
        service_token=os.environ.get("SERVICE_TOKEN"),
    )
