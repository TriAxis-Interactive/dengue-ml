"""Validate dengue-ml ops environment before cron / CI runs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


REQUIRED_LIVE = (
    "BACKEND_API_BASE_URL",
    "SERVICE_TOKEN",
)

OPTIONAL_S3 = (
    "S3_BUCKET",
    "S3_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
)

_PLACEHOLDER_TOKENS = frozenset({"change-me-ml-service", "changeme", "replace-me"})


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def check_env(*, strict: bool = False, require_s3: bool = False) -> list[str]:
    """Return human-readable problems (empty = ok)."""
    problems: list[str] = []
    for key in REQUIRED_LIVE:
        val = (os.environ.get(key) or "").strip()
        if not val:
            problems.append(f"missing {key}")
        elif (
            strict
            and key == "SERVICE_TOKEN"
            and val.lower() in _PLACEHOLDER_TOKENS
        ):
            problems.append(f"{key} still has placeholder value")

    if require_s3:
        for key in OPTIONAL_S3:
            if not (os.environ.get(key) or "").strip():
                problems.append(f"missing {key} (required with --require-s3)")
    else:
        bucket = (os.environ.get("S3_BUCKET") or "").strip()
        if bucket and strict:
            for key in ("S3_REGION", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
                if not (os.environ.get(key) or "").strip():
                    problems.append(f"S3_BUCKET set but {key} empty")

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Optional dotenv to load when vars are unset (default: .env)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Reject placeholder SERVICE_TOKEN and incomplete S3 when bucket set",
    )
    parser.add_argument(
        "--require-s3",
        action="store_true",
        help="Require all S3_* / AWS_* keys (photo pull from object storage)",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Print problems but exit 0 (dry-run / local smoke)",
    )
    args = parser.parse_args(argv)

    _load_dotenv(args.env_file)
    problems = check_env(strict=args.strict, require_s3=args.require_s3)
    if problems:
        for p in problems:
            print(f"check_prod_env: {p}", file=sys.stderr)
        return 0 if args.allow_missing else 1

    base = (os.environ.get("BACKEND_API_BASE_URL") or "")[:48]
    print(f"check_prod_env: ok (BACKEND_API_BASE_URL={base!r})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
