"""CLI: python -m dengue_ml.cnn"""

from __future__ import annotations

import argparse
import json

from dengue_ml.cnn.infer import DEFAULT_CNN_MODEL_VERSION
from dengue_ml.cnn.pipeline import process_pending_photos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Poll pending photos and POST CnnResultBatch to dengue-backend"
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--service-token", default=None)
    parser.add_argument("--model-version", default=DEFAULT_CNN_MODEL_VERSION)
    parser.add_argument("--page-size", type=int, default=50)
    parser.add_argument(
        "--dry-run-pending",
        action="store_true",
        help="Only GET pending list and print JSON (no scoring/POST)",
    )
    parser.add_argument(
        "--ops-log",
        type=str,
        default=None,
        help="Append one JSON summary line for cron/ops monitoring",
    )
    args = parser.parse_args(argv)

    if args.dry_run_pending:
        from dengue_ml.cnn.publish import fetch_pending_photos

        payload = fetch_pending_photos(
            base_url=args.base_url,
            service_token=args.service_token,
            page_size=args.page_size,
        )
        print(json.dumps(payload, indent=2))
        return 0

    summary = process_pending_photos(
        base_url=args.base_url,
        service_token=args.service_token,
        model_version=args.model_version,
        page_size=args.page_size,
    )
    print(json.dumps(summary, indent=2))
    if args.ops_log:
        from pathlib import Path
        from datetime import datetime, timezone

        path = Path(args.ops_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "job": "cnn_pending",
            **summary,
        }
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    # Non-zero if any download/score errors (cron alerting).
    return 1 if summary.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
