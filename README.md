# dengue-ml

Training and inference for the Dengue Early-Warning system.

This repository owns all machine learning work for Sri Lanka dengue forecasting and citizen-photo breeding-site detection. It stays heavy on purpose so training and experimentation never block the backend, web, or mobile apps.

## What this repo does

- **Forecasting** — Train models (e.g. LightGBM, LSTM) on historical dengue incident and death data (CSV / XLSX / PDF). Use past surveillance to predict future incidence risk.
- **CNN analysis** — Train and run image models on citizen-uploaded breeding-site photos pulled from S3 via the backend.
- **Periodic retraining** — Accept ongoing data updates through cron jobs after the initial dataset load.
- **Export results only** — Publish prediction and CNN outputs for the backend to consume. Model artifacts are versioned and exported; they are not served from this repo at runtime for other services.

## What this repo does not do

- Host public APIs for the web or mobile apps
- Store citizen photos long-term (S3, accessed through the backend)
- Own the shared API contract (see `dengue-shared`)
