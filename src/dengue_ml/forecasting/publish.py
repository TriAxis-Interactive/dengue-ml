"""POST ForecastBatch to dengue-backend (ADR 003).

Uses BACKEND_API_BASE_URL + SERVICE_TOKEN from the environment (.env.example).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import httpx

from dengue_ml.forecasting.export import (
    build_forecast_batch_from_processed,
    validate_forecast_batch,
    write_forecast_batch,
)

FORECASTS_PATH = "/internal/ml/forecasts"
DEFAULT_BASE_URL = "http://localhost:8000/v1"


class PublishError(RuntimeError):
    """Raised when config is incomplete or the backend rejects the batch."""


def load_forecast_batch(path: str | Path) -> dict[str, Any]:
    """Load a ForecastBatch JSON file."""
    raw = Path(path).read_text(encoding="utf-8")
    batch = json.loads(raw)
    if not isinstance(batch, dict):
        raise PublishError(f"expected JSON object in {path}")
    errs = validate_forecast_batch(batch)
    if errs:
        raise PublishError("ForecastBatch validation failed:\n- " + "\n- ".join(errs))
    return batch


def resolve_publish_config(
    *,
    base_url: str | None = None,
    service_token: str | None = None,
) -> tuple[str, str]:
    """Resolve API base URL and service token from args or environment."""
    url = (base_url or os.environ.get("BACKEND_API_BASE_URL") or DEFAULT_BASE_URL).rstrip(
        "/"
    )
    token = service_token if service_token is not None else os.environ.get("SERVICE_TOKEN")
    if not token:
        raise PublishError(
            "SERVICE_TOKEN is required (set env or pass --service-token)"
        )
    return url, token


def publish_forecast_batch(
    batch: dict[str, Any],
    *,
    base_url: str,
    service_token: str,
    client: httpx.Client | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """
    POST ForecastBatch to `/internal/ml/forecasts`.

    Returns the AcceptedResponse body (`accepted`, `count`).
    """
    errs = validate_forecast_batch(batch)
    if errs:
        raise PublishError("ForecastBatch validation failed:\n- " + "\n- ".join(errs))

    url = f"{base_url.rstrip('/')}{FORECASTS_PATH}"
    headers = {
        "Authorization": f"Bearer {service_token}",
        "Content-Type": "application/json",
    }
    owns_client = client is None
    http = client or httpx.Client(timeout=timeout_s)
    try:
        response = http.post(url, json=batch, headers=headers)
    finally:
        if owns_client:
            http.close()

    if response.status_code != 202:
        detail = response.text
        try:
            detail = json.dumps(response.json())
        except Exception:
            pass
        raise PublishError(
            f"backend returned HTTP {response.status_code} for {url}: {detail}"
        )

    payload = response.json()
    if not isinstance(payload, dict):
        raise PublishError("backend response is not a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Publish hybrid ForecastBatch to "
            "POST {BACKEND_API_BASE_URL}/internal/ml/forecasts"
        )
    )
    parser.add_argument(
        "--batch",
        type=Path,
        default=None,
        help="Existing ForecastBatch JSON (default: build from --cases/--weather)",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path("data/processed/weekly_cases_clean.csv"),
    )
    parser.add_argument(
        "--weather",
        type=Path,
        default=Path("data/processed/weekly_weather.csv"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write the batch JSON before POST",
    )
    parser.add_argument("--model-version", default=None)
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override BACKEND_API_BASE_URL (e.g. http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--service-token",
        default=None,
        help="Override SERVICE_TOKEN",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate / optionally write JSON; do not POST",
    )
    args = parser.parse_args(argv)

    if args.batch is not None:
        batch = load_forecast_batch(args.batch)
    else:
        kwargs: dict[str, Any] = {}
        if args.model_version:
            kwargs["model_version"] = args.model_version
        batch = build_forecast_batch_from_processed(
            args.cases,
            args.weather,
            **kwargs,
        )
        errs = validate_forecast_batch(batch)
        if errs:
            raise SystemExit("ForecastBatch validation failed:\n- " + "\n- ".join(errs))

    if args.out is not None:
        path = write_forecast_batch(batch, args.out)
        print(f"wrote {path} items={len(batch['items'])}")

    if args.dry_run:
        print(
            f"dry-run ok items={len(batch['items'])} "
            f"modelVersion={batch['modelVersion']}"
        )
        return 0

    base_url, token = resolve_publish_config(
        base_url=args.base_url,
        service_token=args.service_token,
    )
    result = publish_forecast_batch(batch, base_url=base_url, service_token=token)
    print(
        f"published accepted={result.get('accepted')} count={result.get('count')} "
        f"modelVersion={batch['modelVersion']} → {base_url}{FORECASTS_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
