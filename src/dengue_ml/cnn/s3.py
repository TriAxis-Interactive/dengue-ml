"""Optional S3 photo download for the CNN pending loop (ADR 003)."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse


def s3_configured() -> bool:
    return bool(os.getenv("S3_BUCKET") or os.getenv("AWS_S3_BUCKET"))


def parse_s3_ref(job: dict[str, Any]) -> tuple[str, str] | None:
    """
    Return (bucket, key) from a pending job.

    Accepts ``s3Key`` (+ optional ``s3Bucket`` / env bucket), or
    ``photoUrl`` shaped like ``s3://bucket/key``.
    """
    key = job.get("s3Key") or job.get("s3_key")
    bucket = (
        job.get("s3Bucket")
        or job.get("s3_bucket")
        or os.getenv("S3_BUCKET")
        or os.getenv("AWS_S3_BUCKET")
    )
    if key and bucket:
        return str(bucket), str(key).lstrip("/")

    url = str(job.get("photoUrl") or "")
    if url.startswith("s3://"):
        parsed = urlparse(url)
        b = parsed.netloc
        k = parsed.path.lstrip("/")
        if b and k:
            return b, k
    return None


def download_s3_bytes(bucket: str, key: str) -> bytes:
    try:
        import boto3
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "boto3 required for S3 photo download; pip/uv add boto3"
        ) from exc

    client = boto3.client(
        "s3",
        region_name=os.getenv("S3_REGION") or os.getenv("AWS_REGION") or None,
    )
    obj = client.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()


def fetch_job_image_bytes(job: dict[str, Any], *, http_get) -> tuple[bytes, dict[str, Any]]:
    """
    Prefer S3 when the job carries an S3 ref and credentials are usable;
    otherwise HTTP GET ``photoUrl``.

    ``http_get`` is a callable(url) -> response with .status_code and .content
    (e.g. httpx.Client.get).
    """
    extras: dict[str, Any] = {}
    s3_ref = parse_s3_ref(job)
    if s3_ref is not None:
        bucket, key = s3_ref
        extras["storage"] = "s3"
        extras["s3Bucket"] = bucket
        extras["s3Key"] = key
        try:
            return download_s3_bytes(bucket, key), extras
        except Exception as exc:  # noqa: BLE001 — fall back to HTTP
            extras["s3Error"] = str(exc)

    photo_url = str(job.get("photoUrl") or "")
    extras["storage"] = "http"
    resp = http_get(photo_url)
    extras["downloadStatus"] = resp.status_code
    if resp.status_code != 200:
        return b"", extras
    return resp.content, extras
