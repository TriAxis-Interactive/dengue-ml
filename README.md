# dengue-ml

Training and inference for the Dengue Early-Warning system.

This repository owns all machine learning work for Sri Lanka dengue forecasting and citizen-photo breeding-site detection. It stays heavy on purpose so training and experimentation never block the backend, web, or mobile apps.

## What this repo does

- **Forecasting** — Train models (e.g. LightGBM, LSTM) on historical dengue incident data (CSV / XLSX). Use past surveillance to predict future incidence risk.
- **CNN analysis** — Train and run image models on citizen-uploaded breeding-site photos pulled from S3 via the backend.
- **Periodic retraining** — Accept ongoing data updates through cron jobs after the initial dataset load.
- **Export results only** — Publish prediction and CNN outputs for the backend to consume. Model artifacts are versioned and exported; they are not served from this repo at runtime for other services.

## What this repo does not do

- Host public APIs for the web or mobile apps
- Store citizen photos long-term (S3, accessed through the backend)
- Own the shared API contract (see `dengue-shared`)
- Build the authority “historical dashboard” UI (Phase 1 uses notebooks only; product UI is `dengue-web`)

## Current progress (Phase 1)

Per `dengue-shared` ADR 002 / ADR 006:

| Step | Status | Where |
|------|--------|--------|
| Load weekly cases | Done | `data/raw/srilanka_weekly_data.xlsx` (gitignored) |
| EDA | Done | `notebooks/01_eda.ipynb` |
| Clean → analysis-ready table | Done | `src/dengue_ml/data/preprocessing.py` → `data/processed/weekly_cases_clean.csv` |
| Sample excerpt (tracked) | Done | `data/sample/weekly_cases_sample.csv` |
| Module 1 baselines (lags / naïve / seasonal-naïve / rolling-origin) | **Closed** (`feat/forecast-baseline-lags`) | `forecasting/baselines.py`, `evaluate.py`, `02_baselines.ipynb` |
| Case-only LightGBM / ETS (same validation) | Done — **did not beat naïve MAE** | `forecasting/train_lgbm.py`, fast ETS in `evaluate.py` |
| Weather ingest (NASA POWER → weekly RDHS) | **Closed** (merged `feat/forecast-weather-covariates`) | `data/weather*.py`, `data/reference/rdhs_centroids.csv` |
| Weather lag features + re-score vs naïve | Done — full-horizon weather LGBM loses | leak-free lags in `feature_engineering.py` |
| Hybrid h=1 LGBM + naïve h≥2 | **Closed** — **beats naïve MAE** | `hybrid_h1_naive` in `evaluate.py`; ADR 007 in `dengue-shared` |
| COVID interruption (exclude / down-weight) | **Promoted exclude** (`feat/forecast-covid-interruption`) | Drop 2020–2022 from LGBM train; see ablation CSV |
| Regime-aware wrapper (`regime_hybrid`) | **Evaluated** — does not beat hybrid overall | Normal≡hybrid; abnormal→persistence-heavy h=1 |
| Forecast export → backend (ADR 003) | **Done on `main`** | `export.py` + `publish.py` → POST `/internal/ml/forecasts` |
| Forecasting track (Modules 1–2 + export/publish) | **Closed** | Next ML epic: CNN (habitat photos) |
| CNN habitat loop (pending → score → results) | **On `main`** | `src/dengue_ml/cnn/` |
| CNN labeled train → sklearn v1 scorer | **Done** | HITL-reviewed `cnn_labeled/` + sklearn artifact |
| CNN transfer model (MobileNetV3) | **Done** (`ml/cnn-v2-hitl-torch-ops`) | `cnn/torch_model.py` → `models/cnn_torch_v1.pt` |
| CNN ops (S3 pull + daily cron) | **Done** | `cnn/s3.py`, `scripts/ops_daily.py`, host cron `scripts/cron_ops_daily.example.sh` (+ `.ps1`); CI template `scripts/ops-scheduled.yml.example` (copy into `.github/workflows/` with `workflow` scope) |
| Prod env preflight | **Done** | `scripts/check_prod_env.py` + `.env.example` (`SERVICE_TOKEN`, `BACKEND_API_BASE_URL`, optional `S3_*`) |
| HITL retrain (bootstrap+citizen merge) | **Done** | `scripts/prepare_hitl_train_dir.py`; `ops_daily.py --retrain-torch` merges by default |
| Model artifact ship path | **Done** | Allowlisted `models/cnn_*.joblib|.pt` + `models/MANIFEST.json` (`scripts/write_model_manifest.py`) |
| Forecast polish (intervals / neighbor lags) | **Done (scoped)** | Horizon residual-quantile bands in `export.py`; `neighbor_cases_lag_*` in features |

### Module 1 verdict

**Naïve is the case-only champion on MAE** (rolling-origin: `min_train=104`, `horizon=4`, `step=13`).

Notebooks remain the place to re-run experiments; **current champion metrics and plots live here** so the repo frontpage shows Module 1 without opening Jupyter. Replace these figures when a later module beats this bar.

| Model | MAE | Beats naïve MAE? |
|-------|----:|:-----------------|
| **naïve** | **12.95** | — |
| LightGBM (Δcases) | 16.18 | No |
| ETS (drift + seasonal blend) | 26.79 | No |
| Seasonal-naïve | 35.60 | No |

Source table: [`data/sample/baseline_vs_naive_comparison.csv`](data/sample/baseline_vs_naive_comparison.csv). Reproducible narrative: [`notebooks/02_baselines.ipynb`](notebooks/02_baselines.ipynb).

#### Block MAE (naïve wins)

![Module 1 block MAE by model](data/sample/module1_mae_by_model.png)

#### MAE by forecast horizon

![Module 1 MAE by horizon step](data/sample/module1_mae_by_horizon.png)

LightGBM nearly ties naïve at h=1, then loses as the horizon grows (h=4 is much worse).

#### Example point forecasts (COL, latest origin)

![COL latest-origin actual vs naïve / LightGBM / ETS](data/sample/module1_point_forecasts_COL.png)

The cleaned panel is keyed by **`rdhs_code`** (26 RDHS units, Kalmunai = `KLM`), aligned with `dengue-shared` `constants/rdhs.json`. Admin API `districtCode` (25) stays in shared for product contracts.

Rebuild the processed case file:

```bash
uv run python -c "from pathlib import Path; from dengue_ml.data.preprocessing import build_processed_weekly_cases; r=Path('.'); build_processed_weekly_cases(r/'data/raw/srilanka_weekly_data.xlsx', r/'data/processed/weekly_cases_clean.csv', sample_path=r/'data/sample/weekly_cases_sample.csv')"
```

Rebuild weekly weather from NASA POWER (uses `data/reference/rdhs_centroids.csv`; caches daily chunks under `data/raw/nasa_power/`):

```bash
uv run python -c "from pathlib import Path; from dengue_ml.data.weather import build_processed_weekly_weather; build_processed_weekly_weather(Path('data/processed/weekly_cases_clean.csv'))"
```

### Module 2 weather covariates

**Closed** on `main` (PR #4). Decision record: [`dengue-shared` ADR 007](https://github.com/TriAxis-Interactive/dengue-shared/blob/main/docs/decisions/007-module2-weather-hybrid-champion.md).

Leak-free weather lags (`rainfall` / `temp` / `humidity` lag 0–4 + past-only 4-week rolling) joined to case features. Same rolling-origin protocol as Module 1 (`min_train=104`, `horizon=4`, `step=13`).

Ablation showed full-horizon weather LightGBM still loses on MAE; the win comes from **`hybrid_h1_naive`**: weather LightGBM blended with naïve at **h=1 only** (`hybrid_h1_blend=0.7`), then lag-1 naïve for **h≥2**. Narrative notebook: [`notebooks/03_weather_covariates.ipynb`](notebooks/03_weather_covariates.ipynb).

**Module 2 champion (block MAE):** `hybrid_h1_naive` with **COVID years excluded from LightGBM training** ≈ **12.9378** vs naïve ≈ **12.9492** (was ≈12.9415 when ignoring the interruption).

#### COVID interruption handling

Inspired by Talagala (R Medicine 2025): 2020–2022 WER counts are partly reporting noise. Ablation on the hybrid path (`data/sample/covid_interruption_ablation.csv`):

| Config | Hybrid MAE | vs naïve | vs ignore-COVID hybrid |
|--------|----------:|---------:|-----------------------:|
| **exclude 2020–2022 (promoted)** | **12.9378** | beats | better |
| ignore interruption (Module 2 default before) | 12.9415 | beats | — |
| down-weight ×0.3 | 12.9425 | beats | worse |
| down-weight ×0.1 | 12.9426 | beats | worse |

Do **not** invent COVID-era cases (Talagala Approach 2). Eval defaults `interruption_mode="exclude"` for LightGBM / hybrid fits.

#### Regime-aware wrapper (normal vs abnormal)

`regime_hybrid`: detect an abrupt drop at the origin (latest week &lt; 50% of prior 8-week median) → use persistence-heavy h=1 blend (0.95); otherwise identical to `hybrid_h1_naive` (blend 0.7). COVID exclude still applies to LGBM training.

| Scope | Model | MAE | Notes |
|-------|-------|----:|-------|
| Overall | **hybrid_h1_naive** | **12.9378** | Champion (still) |
| Overall | regime_hybrid | 12.9404 | Beats naïve; slightly behind hybrid |
| Overall | naïve | 12.9492 | — |
| Normal blocks (n=1466) | hybrid = regime_hybrid | 14.4963 | **No harm** vs hybrid on normal |
| Abnormal blocks (n=380) | hybrid | **6.9256** | Best on this slice |
| Abnormal blocks | regime_hybrid | 6.9379 | Between hybrid and naïve |
| Abnormal blocks | naïve | 6.9434 | — |

Tables: [`regime_hybrid_vs_naive.csv`](data/sample/regime_hybrid_vs_naive.csv), [`regime_hybrid_slice_comparison.csv`](data/sample/regime_hybrid_slice_comparison.csv). Wrapper is available for ops “adapt when flagged”; **do not replace** the hybrid champion until a detector/blend wins overall MAE.

#### Overall (all RDHS)

| Model | MAE | Beats naïve MAE? |
|-------|----:|:-----------------|
| **hybrid_h1_naive** (COVID exclude) | **12.94** | **Yes** |
| naïve | 12.95 | — |
| LightGBM + weather (all h) | 16.17 | No |
| Seasonal-naïve | 35.60 | No |

#### Block MAE (hybrid wins)

![Module 2 block MAE](data/sample/module2_mae_by_model.png)

#### By horizon (MAE)

| h | naïve | hybrid_h1_naive | LightGBM + weather | Seasonal-naïve |
|--:|------:|----------------:|-------------------:|---------------:|
| 1 | 11.08 | **11.04** | 11.05 | 32.32 |
| 2 | 13.32 | 13.32 | 15.77 | 35.83 |
| 3 | 14.67 | 14.67 | 17.35 | 35.77 |
| 4 | 12.73 | 12.73 | 20.51 | 38.49 |

![Module 2 MAE by horizon](data/sample/module2_mae_by_horizon.png)

Hybrid matches naïve for h≥2 by construction; the MAE edge is entirely from **h=1**. Full-horizon weather LightGBM diverges badly by h=4.

#### High-volume RDHS (top quartile: COL, GAM, KAN, KAL, JAF, KUR, RAT)

| Model | MAE | Beats naïve MAE? |
|-------|----:|:-----------------|
| **hybrid_h1_naive** (COVID exclude) | **26.45** | **Yes** |
| naïve | 26.47 | — |
| LightGBM + weather (all h) | 35.28 | No |
| Seasonal-naïve | 80.18 | No |

![Module 2 high-volume MAE by horizon](data/sample/module2_mae_high_volume_by_horizon.png)

#### Example point forecasts (COL, hybrid vs naïve / weather LightGBM)

![COL latest-origin actual vs naïve / hybrid / weather LightGBM](data/sample/module2_point_forecasts_COL.png)

Tables: [`weather_vs_naive_comparison.csv`](data/sample/weather_vs_naive_comparison.csv), [`weather_vs_naive_high_volume.csv`](data/sample/weather_vs_naive_high_volume.csv), ablation [`forecast_beat_naive_ablation.csv`](data/sample/forecast_beat_naive_ablation.csv).

#### Conclusions (Module 1–2 + COVID)

- Weekly dengue incidence is largely **persistence**; naïve remains the honest multi-step baseline (Module 1 plots above).
- Weather + LightGBM help mainly at **h=1**; full-horizon LGBM is not the production forecaster (Module 2 horizon / COL plots).
- **Exclude 2020–2022** from LightGBM training (do not invent those years); small but honest MAE gain on the hybrid champion.
- Ship **horizon-aware** forecasts: hybrid (or ML) at 1 week, naïve at 2–4 weeks; prefer prediction **intervals** over chasing tiny MAE deltas.
- Backend ingest is live: `POST /v1/internal/ml/forecasts` (`serviceAuth`). Publish with `dengue_ml.forecasting.publish` below.
- **Forecasting track closed** (Modules 1–2 + COVID exclude + export/publish). Do not reopen blend grids unless a model beats the hybrid bar. Next: CNN.

### How to improve prediction quality reliably (by project end)

Keep this checklist in mind for later work; export already follows the first three:

1. **Ship horizon-aware points** — hybrid @ 1 week; naïve @ 2/4 weeks; always beat/track naïve in eval before promoting.
2. **Version every export** — `modelVersion` + `generatedAt` (ADR 003).
3. **Intervals that widen with horizon** — ranges for authorities, not false precision.
4. Later accuracy levers (only if they beat the hybrid bar): spatial/neighbor lags, better weather timing, regime flags for ops — not random new TS architectures.
5. Ops: weekly refresh + live MAE vs naïve; COVID-style exclude/down-weight when a new reporting break is labeled.

### Forecast export (ADR 003)

Champion path → OpenAPI `ForecastBatch` for `POST /internal/ml/forecasts`:

- Week **1** (7d): `hybrid_h1_naive` + COVID exclude  
- Weeks **2 / 4** (14d / 28d): lag-1 **naïve** from last observed level  
- Wider `confidenceLow` / `confidenceHigh` for longer horizons  
- `riskLevel` from trailing percentiles; **KLM summed into AMP** for the 25 `districtCode` contract  
- `modelVersion`: `forecast-hybrid-h1-covidexcl-2026.12.10`

```bash
uv run python -m dengue_ml.forecasting.export
# or with paths:
uv run python -m dengue_ml.forecasting.export --cases data/processed/weekly_cases_clean.csv --weather data/processed/weekly_weather.csv --out data/sample/forecast_batch_sample.json
```

Sample payload: [`data/sample/forecast_batch_sample.json`](data/sample/forecast_batch_sample.json) (75 items = 25 districts × 3 horizons).

### Publish to backend (ADR 003)

Requires matching `SERVICE_TOKEN` with `dengue-backend` (see `.env.example`).

```bash
# copy .env.example → .env and set SERVICE_TOKEN
uv run python -m dengue_ml.forecasting.publish --batch data/sample/forecast_batch_sample.json

# or rebuild from processed CSVs then POST
uv run python -m dengue_ml.forecasting.publish --cases data/processed/weekly_cases_clean.csv --weather data/processed/weekly_weather.csv

# validate only
uv run python -m dengue_ml.forecasting.publish --batch data/sample/forecast_batch_sample.json --dry-run
```

Weekly refresh (manual ops): rebuild export → publish → confirm `GET /v1/forecasts?horizonDays=7` returns 25 districts. Backend in-memory store clears on restart — publish again after restart.

### CNN habitat photos (ADR 003 / 005) — HITL + torch v1

OpenAPI loop: `GET /internal/ml/photos/pending` → score image → `POST /internal/ml/cnn-results`.

Scorer preference: **MobileNetV3 torch** → sklearn RGB-hist → Pillow heuristic. Labels match OpenAPI `CnnLabel`.

**Labeled sample:** `data/sample/cnn_labeled/` is **HITL-reviewed** (`cnn_hitl_reviews.jsonl` + `MANIFEST.json`). Bootstrap photos are Commons habitat categories; citizen-report corrections use the same JSONL schema when admin review (ADR 005) exports them.

```bash
# apply HITL reviews → ImageFolder
uv run python scripts/hitl_apply_reviews.py --seed-from-manifest
uv run python scripts/hitl_apply_reviews.py

# train sklearn and/or torch
uv run python -m dengue_ml.cnn.train --data-dir data/sample/cnn_labeled
uv run python -m dengue_ml.cnn.train --backend torch --epochs 8 --data-dir data/sample/cnn_labeled

# pending cycle (HTTP photoUrl; S3 when job has s3Key / S3_BUCKET set)
uv run python -m dengue_ml.cnn --ops-log data/processed/ops_daily.jsonl

# daily ops + weekly HITL pull / torch retrain (merges bootstrap+citizen)
uv run python scripts/check_prod_env.py --strict
uv run python scripts/ops_daily.py
uv run python scripts/ops_daily.py --hitl-pull --retrain-torch --skip-cnn
# host cron: scripts/cron_ops_daily.example.sh daily|weekly-hitl
# Windows:   scripts/cron_ops_daily.example.ps1 daily|weekly-hitl
# CI (optional): copy scripts/ops-scheduled.yml.example → .github/workflows/ (needs workflow OAuth scope)

# ship weights with ops runs
uv run python scripts/write_model_manifest.py
```

Metrics: [`cnn_sklearn_v1_metrics.json`](data/sample/cnn_sklearn_v1_metrics.json), [`cnn_torch_v1_metrics.json`](data/sample/cnn_torch_v1_metrics.json).  
Weights: [`models/cnn_sklearn_v1.joblib`](models/cnn_sklearn_v1.joblib), [`models/cnn_torch_v1.pt`](models/cnn_torch_v1.pt), [`models/MANIFEST.json`](models/MANIFEST.json).

## Layout

```text
src/dengue_ml/          # installable package (uv / editable)
  data/                 # preprocessing, case features, NASA POWER weather
  forecasting/          # baselines, LightGBM, export, publish, rolling-origin eval
  cnn/                  # habitat photo heuristic + pending/results client (v0)
  utils/                # mae / rmse / mase
scripts/                # data prep (e.g. Commons → cnn_labeled)
notebooks/              # 01_eda; 02_baselines; 03_weather_covariates
data/reference/         # RDHS centroids for weather points
data/raw/               # full extracts + nasa_power cache (gitignored)
data/processed/         # analysis-ready CSVs (gitignored)
data/sample/            # tracked samples + Module 1/2 metrics/plots + cnn_labeled
models/                 # allowlisted Phase-1 CNN weights + MANIFEST.json
```

## Team ownership

| GitHub | Role |
|--------|------|
| **ashmax77** | Sole primary owner of this repo |
| **ssg1113** | Does not edit ML training code; consumes results via backend + web/mobile |

Backend ML-side files: see `dengue-backend/README.md` (ashmax77). Org rules: `dengue-shared/CONTRIBUTING.md`.

## Pinned contract

Pinned: **`dengue-shared` git tag `v0.1.0`** ([ADR 008](https://github.com/TriAxis-Interactive/dengue-aware-Sri-Lanka/blob/v0.1.0/docs/decisions/008-lock-openapi-v0.1.0-web-aligns.md)).  
Repo: https://github.com/TriAxis-Interactive/dengue-aware-Sri-Lanka/tree/v0.1.0  
Use that tag for `ForecastBatch` / enums. Weekly epi geography uses shared **`RdhsCode` / `RDHS_CODES`** (not admin `DistrictCode` alone).

## Python environment (uv — isolated to this repo)

ML dependencies live **only** in `dengue-ml` via [uv](https://docs.astral.sh/uv/). The project is an editable package (`dengue_ml` under `src/`). Local `.venv/` is gitignored and does not affect other repos.

```bash
cd dengue-ml
uv sync                 # create/update .venv + install dengue-ml editable
uv add <package>        # add a runtime dependency
uv add --dev <package>  # add a notebook/dev dependency
```

Run tools inside the project env:

```bash
uv run python -c "import dengue_ml, pandas; print(pandas.__version__)"
uv run --with jupyter jupyter lab   # notebooks; select kernel "Python (dengue-ml)"
```

One-time Jupyter kernel:

```bash
uv run python -m ipykernel install --user --name=dengue-ml --display-name="Python (dengue-ml)"
```

**Source of truth:** `pyproject.toml` + `uv.lock`. Prefer `uv add` over editing requirements by hand.

## Local notes

- Put real datasets under `data/raw/` (gitignored); keep only tiny samples in `data/sample/`.
- Do not commit model weights under `models/` or full `data/processed/` extracts.
- Copy env placeholders from `.env.example` when added; never commit secrets.
- Never install ML packages into the system Python or other repos’ envs for this work.
- If a notebook cannot `import dengue_ml`, select the **Python (dengue-ml)** kernel and re-run `uv sync`.
