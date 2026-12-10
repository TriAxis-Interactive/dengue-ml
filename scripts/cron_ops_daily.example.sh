#!/usr/bin/env bash
# Example host cron (daily 01:30 UTC). Prefer secrets via env file.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python scripts/ops_daily.py --skip-cnn
# When backend + SERVICE_TOKEN are available:
# uv run python -m dengue_ml.cnn --ops-log data/processed/ops_daily.jsonl
