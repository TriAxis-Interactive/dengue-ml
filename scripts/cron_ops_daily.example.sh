#!/usr/bin/env bash
# Example host cron — load secrets from .env then run.
# Daily 01:30 UTC: CNN pending + MAE
# Weekly Sun 02:00 UTC: HITL pull + torch retrain when labels accumulate
# NDCU poll can run independently of issuance.
# Sunday 23:00 Asia/Colombo = 17:30 UTC: rehearsal issue only. Do not add --publish
# until an operator explicitly enables live scheduling.
#
# Crontab:
#   30 1 * * *  /path/to/dengue-ml/scripts/cron_ops_daily.example.sh daily
#   0 2 * * 0   /path/to/dengue-ml/scripts/cron_ops_daily.example.sh weekly-hitl
#   0 12 * * *  /path/to/dengue-ml/scripts/cron_ops_daily.example.sh ndcu-poll
#   30 17 * * 0 /path/to/dengue-ml/scripts/cron_ops_daily.example.sh forecast-rehearsal
#
# Required in .env (or the process environment):
#   BACKEND_API_BASE_URL=https://api.example/v1
#   SERVICE_TOKEN=...
# Optional S3 photo pull:
#   S3_BUCKET= S3_REGION= AWS_ACCESS_KEY_ID= AWS_SECRET_ACCESS_KEY=
#
# CI alternative: copy scripts/ops-scheduled.yml.example into .github/workflows/ (needs workflow scope).
set -euo pipefail
cd "$(dirname "$0")/.."

# shellcheck disable=SC1091
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1090
  source .env
  set +a
fi

uv run python scripts/check_prod_env.py --strict

MODE="${1:-daily}"

if [[ "$MODE" == "daily" ]]; then
  uv run python scripts/ops_daily.py --ops-log data/processed/ops_daily.jsonl
elif [[ "$MODE" == "weekly-hitl" ]]; then
  uv run python scripts/ops_daily.py \
    --skip-cnn \
    --hitl-pull \
    --retrain-torch \
    --hitl-min-images 12 \
    --ops-log data/processed/ops_daily.jsonl
elif [[ "$MODE" == "ndcu-poll" ]]; then
  uv run python -m dengue_ml.data.ndcu poll
  uv run python -m dengue_ml.data.ndcu snapshot
  uv run python -m dengue_ml.forecasting.weekly score
elif [[ "$MODE" == "forecast-rehearsal" ]]; then
  uv run python -m dengue_ml.data.ndcu poll || true
  uv run python -m dengue_ml.forecasting.weekly weather
  uv run python -m dengue_ml.forecasting.weekly issue
  uv run python -m dengue_ml.forecasting.weekly score || true
  uv run python scripts/ops_daily.py --skip-cnn --ops-log data/processed/ops_daily.jsonl
else
  echo "usage: $0 [daily|weekly-hitl|ndcu-poll|forecast-rehearsal]" >&2
  exit 2
fi
