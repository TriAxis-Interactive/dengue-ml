# Machine learning for the **Dengue Early-Warning** system (Sri Lanka)

This repository trains and runs two products:

1. **Weekly incidence forecasts** — how many dengue cases to expect in each district over the next 1–4 weeks.
2. **Breeding-site photo scoring (CNN)** — whether a citizen photo looks like a likely mosquito breeding habitat.

Results are published to **`dengue-backend`** only. Web and mobile apps never call this repo directly.

---

## At a glance

| Product | What it answers | Production model | Primary metric | Honest baseline |
|---------|-----------------|------------------|----------------|-----------------|
| **Forecast** | Next-week (and 2–4 week) case counts by district | **`hybrid_h1_naive`** (`hybrid-h1-naive-w50`) | **MAE** (mean absolute error) | **Naïve** (last week’s count continues) |
| **CNN** | Label for each pending photo | **MobileNetV3** (`cnn_torch_v1`), fallback sklearn / heuristic | **Accuracy** (held-out test set) | Majority / heuristic fallback (ops only) |

| Forecast champion (block MAE) | Value |
|-------------------------------|------:|
| **hybrid_h1_naive** | **12.94** |
| Naïve baseline | 12.95 |
| Full-horizon LightGBM + weather | 16.17 |

| CNN held-out accuracy (n_test = 24) | Value |
|-------------------------------------|------:|
| **Torch MobileNetV3** | **83%** |
| Sklearn RGB-histogram | 58% |

Decision records live in [`dengue-shared`](https://github.com/TriAxis-Interactive/dengue-shared) (ADR 002–011). Contract pin: OpenAPI **`v0.1.3`**.

---

## How data flows

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    Cases[Weekly case panel]
    Weather[NASA POWER weather]
    Photos[Citizen photos in S3]
  end

  subgraph ml [dengue-ml]
    Forecast[hybrid_h1_naive export]
    CNN[Torch / sklearn scorer]
  end

  subgraph out [Outputs via backend]
    FB[ForecastBatch weekly]
    CR[CNN results daily]
    Web[dengue-web dashboard]
  end

  Cases --> Forecast
  Weather --> Forecast
  Photos --> CNN
  Forecast -->|POST /internal/ml/forecasts| FB
  CNN -->|POST /internal/ml/cnn-results| CR
  FB --> Web
  CR --> Web
```

**This repo does:** train, evaluate, batch-infer, and publish results.  
**This repo does not:** host public APIs, store photos long-term, or own the OpenAPI contract (`dengue-shared`).

---

## 1. Incidence forecast — what the model does

### Problem

Given historical **weekly dengue cases** for 26 RDHS units (Sri Lanka) plus **rainfall, temperature, and humidity**, predict cases for horizons of **1, 2, and 4 weeks**.

### Production rule (horizon-aware)

| Horizon | Method | Why |
|--------:|--------|-----|
| **1 week** | Weather **LightGBM** blended with naïve (`hybrid_h1_blend ≈ 0.7`) | Trees help most at the short step |
| **2–4 weeks** | **Naïve** (repeat last observed week) | Full-horizon ML loses badly; persistence is more honest |

COVID-era reporting noise (**2020–2022**) is **excluded from LightGBM training** (not invented). Eval and export use that setting.

Shipped `modelVersion`: `forecast-hybrid-h1-covidexcl-2026.12.10`.

### Features (leak-free)

- Case lags / rolling stats / calendar encodings  
- Weather lags and short rolling windows (no future weather)  
- Optional neighbor case lags (nearby RDHS)  
- Export adds **confidence bands that widen with horizon** and a **risk level** from recent percentiles  

Geography: training uses **`rdhs_code`** (26 units, Kalmunai = `KLM`). The API’s 25 `districtCode` list sums **KLM into AMP** on export.

Rationale and tradeoffs for this design: [§4 Why we chose these models](#4-why-we-chose-these-models-tradeoffs--architecture).

---

## 2. How we evaluate forecasts

Two protocols (ADR 009 / 010). **Weather is out of the new walk-forward zoo** for now; production export stays `hybrid_h1_naive`.

### Baseline protocol (Modules 1–2) — rolling-origin

| Setting | Value |
|---------|------:|
| Minimum training history | 104 weeks |
| Forecast horizon | 4 weeks |
| Origin step | 13 weeks |
| Primary score | **MAE** (lower is better) |
| Also reported | RMSE, MASE |

Published Module 2 rule: beat **naïve MAE** under this protocol. That justified shipping **`hybrid_h1_naive`**.

### Promotion protocol (next) — walk-forward, cases-only

| Setting | Value |
|---------|-------|
| Train cut | ≤ **2026 week 37** inclusive |
| Holdout | **2026 W38–50** inclusive (13 weeks × 26 RDHS) |
| Loop | Predict direct **h=1…4** → reveal actual **t+1** → score → advance. Models stay frozen. |
| Features | **Cases-only** first. Weather ablation only if a cases-only candidate beats naïve. |
| Metrics | Next-week **MAE** is primary. Report coverage; do not declare a winner on incomplete NDCU data. |
| Labels | Train on the local 2006–W37 panel. Score and weekly-feed **NDCU suspected cases** from dengue.health.gov.lk. The two series are not interchangeable, so MAE includes the series break. |
| Export bar | **`hybrid_h1_naive`** is the selected production model after the W38–W50 comparison |

Code: `python -m dengue_ml.forecasting.benchmark`, `run_cases_only_walk_forward`, zoo helpers in `dengue_ml.forecasting.zoo`.

### Selected production model

**`hybrid_h1_naive`** is the selected model for production work. The active registered version is **`hybrid-h1-naive-w50`**, fitted through 2026 W50 with cutoff 2026-12-07. Next-week RDHS MAE against NDCU suspected cases is the selection metric. Hybrid is the production choice because it has the most stable next-week error across the scored window: lowest median MAE and best mean weekly rank on W38–W50, and the lowest mean MAE on the NDCU weekly-refit weeks W39–W50.

| Model | W38–W50 mean MAE | W38–W50 median MAE | W38–W50 mean rank | W39–W50 mean MAE | Weekly wins | Top-3 weeks |
|-------|-----------------:|-------------------:|------------------:|-----------------:|------------:|------------:|
| **`hybrid_h1_naive`** | 15.14 | **10.95** | **2.62** | **12.39** | **4** | **10** |
| `dlinear` | **14.91** | 11.98 | 3.77 | 13.06 | 3 | 5 |
| `lightgbm` | 15.53 | 11.29 | 3.62 | 12.74 | 0 | 8 |
| `catboost` | 15.60 | 11.57 | 4.23 | 12.78 | 2 | 3 |
| `xgboost` | 15.83 | 12.25 | 4.69 | 13.11 | 0 | 4 |
| `ridge` | 16.30 | 13.35 | 5.00 | 13.68 | 1 | 3 |
| `nhits` | 16.37 | 13.82 | 4.08 | 13.83 | 3 | 6 |

Rejected candidates:

| Model | Why it was not selected |
|-------|-------------------------|
| `ridge` | Highest mean rank. W38–W50 mean MAE 16.30 and W39–W50 mean MAE 13.68, both above hybrid. |
| `lightgbm` | Closest cases-only alternative on W39–W50 mean MAE (12.74), with no weekly win and a weaker median and rank than hybrid. |
| `xgboost` | No weekly win. W38–W50 mean MAE 15.83 and mean rank 4.69. |
| `catboost` | Two weekly wins, but mean MAE, median MAE, and rank stay behind hybrid on both scored windows. |
| `nhits` | Three weekly wins, with the highest W38–W50 mean MAE (16.37) and a large W39 error (16.89). |
| `dlinear` | Lowest W38–W50 mean MAE only because W38 errors are much larger than later weeks. On W39–W50 its mean MAE is 13.06, and on W38–W50 its median MAE and mean rank are worse than hybrid. |

Weeks 2–4 stay on last-observed persistence, matching the hybrid rule used at issue time.

Deadline replay uses the **Sunday 23:00 Asia/Colombo** issue time. If reports are late, the next calendar week is predicted directly with an extra lead; late forecasts are not relabelled as live.

Reproducible notebooks:

- [`notebooks/02_baselines.ipynb`](notebooks/02_baselines.ipynb) — case-only forecast baselines  
- [`notebooks/03_weather_covariates.ipynb`](notebooks/03_weather_covariates.ipynb) — weather covariates + hybrid champion  


---

## 3. Baselines we compare against

| Baseline / model | Idea | Role |
|------------------|------|------|
| **Naïve** | Tomorrow = last observed week | **Primary bar** — any ML must beat this on MAE |
| **Seasonal-naïve** | Same week last year | Strong seasonality check; usually much worse MAE here |
| **ETS** | Classical exponential smoothing blend | Case-only statistical reference |
| **LightGBM (cases only)** | Gradient boosting on lags / calendar | Case-only ML — did **not** beat naïve overall |
| **LightGBM + weather (all horizons)** | Same boosting + weather features at every step | Weather ML — helps at h=1, fails at h=4 |
| **`hybrid_h1_naive`** | ML only at h=1; naïve thereafter | **Production champion** |
| **`regime_hybrid`** | Persistence-heavy blend when an abrupt drop is detected | Evaluated; **does not** beat hybrid overall |

---

## 4. Why we chose these models (tradeoffs & architecture)

Choices follow measured MAE under fixed protocols—not preference for complex models. Architectural rules live in `dengue-shared` ADR 002–011.

### Weekly incidence forecast

| Choice | Why we chose it | Tradeoff / what we gave up |
|--------|-----------------|----------------------------|
| **Naïve as the promotion bar** | Weekly counts are sticky; last week is hard to beat. Forces honesty before shipping ML. | A “fancier” model can look good in demos and still fail this bar |
| **LightGBM (not LSTM / TFT first)** | Fast to train, works on tabular lags + weather, easy to ablate. Trees on **Δcases** avoid raw-level extrapolation issues. | Less natural for long sequence memory; we accept that because deep TS did not earn priority after naïve won case-only |
| **Weather features (NASA POWER)** | Rainfall / temp / humidity are epidemiologically relevant and available on a schedule | Satellite/reanalysis ≠ station truth; must stay **leak-free** (no future weather at predict time) |
| **`hybrid_h1_naive` in production** | Weather LightGBM helps at **h=1**; full-horizon LGBM **loses** MAE vs naïve. Hybrid keeps the win and uses naïve where ML hurts | Absolute MAE gain is **small**; product value is honesty at 2–4 weeks, not a large accuracy jump |
| **Blend ≈ 0.7 at h=1** | Shrinks ML toward naïve so one bad tree forecast cannot dominate | Not a pure ML point forecast; authorities see a blended next-week number |
| **Exclude 2020–2022 from LGBM train** | WER counts in COVID years mix reporting noise (Talagala-style); exclude beat ignore/down-weight in ablation | Less training data; we **do not invent** those years |
| **Reject `regime_hybrid` as champion** | Abrupt-drop detector did not beat hybrid **overall** MAE | Ops may still *flag* regimes later; detector must win the protocol first |
| **Intervals that widen with horizon** | Longer steps are persistence-only → wider residual-quantile bands | Not calibrated conformal coverage (yet); ranges are indicative, not formal guarantees |
| **RDHS panel → 25 `districtCode` on export** | Kalmunai (`KLM`) is real surveillance; product districts stay 25 by summing KLM into AMP | Training geography ≠ admin dropdown without that mapping |
| **Batch export → backend only** | Keeps heavy ML off the public API; web reads forecasts from backend | Not real-time; weekly (or on-demand) publish job required |

```mermaid
flowchart TB
  subgraph considered [Considered]
    N[Naïve]
    SN[Seasonal-naïve]
    ETS[ETS]
    L0[LightGBM cases-only]
    Lw[LightGBM + weather all h]
    Hy[hybrid_h1_naive]
    Rg[regime_hybrid]
    DL[LSTM / deep TS]
  end

  subgraph ship [Shipped]
    Hy
  end

  N -->|bar every candidate must beat| Hy
  L0 -.->|lost overall MAE| X1[Not shipped]
  Lw -.->|lost multi-step MAE| X1
  Rg -.->|no overall win| X1
  DL -.->|deferred: same sticky failure risk| X1
  ETS -.->|lost MAE| X1
  SN -.->|lost MAE| X1
```

**Architectural decisions (forecast)**

1. **Baseline-first** — case-only baselines before weather (ADR 002).  
2. **Dual validation** — keep Module 1/2 rolling-origin narrative; **next research** uses walk-forward holdout (ADR 009).
3. **Cases-only zoo first** — lags + naïve/Ridge/LGBM/XGB/CatBoost/N-HiTS/DLinear under a frozen W37 walk-forward; weather ablation only if a cases-only candidate beats naïve (ADR 010).
4. **Horizon-aware product** — ML-assisted at 1 week; naïve at 2–4 weeks for the **shipped** hybrid (ADR 007). Export does not auto-switch when cases-only beats naïve.
5. **Supervised refresh, not RL** — retrain/fine-tune on new official series; register a new `modelVersion` (ADR 004).
6. **Results-only handoff** — `ForecastBatch` via `POST /internal/ml/forecasts` (ADR 003); weekly actuals via `ActualsSource` CSV drop (ADR 011).

### Breeding-site CNN

| Choice | Why we chose it | Tradeoff / what we gave up |
|--------|-----------------|----------------------------|
| **Classification labels (`CnnLabel`)** | Matches OpenAPI and authority review UI; three-way label is enough for v1 triage | Not full object detection / bounding boxes in the shipped scorer |
| **MobileNetV3 (torch) as preferred scorer** | Transfer learning beats hand-crafted RGB histograms on the labeled sample (~83% vs ~58% test accuracy); small enough for CPU batch jobs | Needs torch + weights on the worker; slower cold start than sklearn |
| **Sklearn RGB-histogram fallback** | Tiny artifact, no GPU, useful when torch weights are missing | Weak on real photo diversity; easy to overfit color statistics |
| **Pillow heuristic last resort** | Keeps the pending→results loop alive if both models fail to load | Lowest quality; ops should treat as degraded mode |
| **Daily pending queue (not sync-on-upload)** | Decouples mobile upload latency from ML; retries via cron (ADR 003) | Results can lag up to the job interval |
| **HITL corrections + supervised retrain** | Authorities fix labels; we fine-tune on reviews (ADR 005 / 004)—not reinforcement learning | Needs review throughput; bootstrap Commons labels until citizen volume is enough |
| **Merge bootstrap + citizen before retrain** | Guarantees ≥12 images so weekly torch jobs can run before HITL scale | Commons categories ≠ Sri Lanka citizen photos; monitor drift as real labels grow |
| **S3 via backend metadata** | Photos stay in object storage; ML pulls by URL/`s3Key` | Requires `S3_*` secrets for private objects |

```mermaid
flowchart TB
  subgraph cnn_choices [CNN stack]
    TV[MobileNetV3 torch]
    SK[Sklearn RGB-hist]
    HZ[Heuristic]
  end

  TV -->|preferred| Out[CnnLabel + confidence]
  SK -->|if no .pt| Out
  HZ -->|if no models| Out

  HITL[Authority HITL reviews] -->|periodic supervised retrain| TV
```

**Architectural decisions (CNN)**

1. **Score asynchronously** — mobile → backend/S3 → ML cron → CNN results API.  
2. **Prefer accuracy, keep fallbacks** — torch → sklearn → heuristic so ops never hard-stops the queue.  
3. **Human-in-the-loop for improvement** — corrections drive the next weights; no RL on habitat labels.  
4. **Versioned artifacts** — `models/MANIFEST.json` + `modelVersion` on results for audit/rollback.

### What we explicitly did *not* choose (yet)

| Idea | Why not now |
|------|-------------|
| Always-on GPU serving | Workloads are **batch** (weekly forecast, daily photos); cron/start-stop is enough |
| Web/mobile calling `dengue-ml` directly | Breaks isolation and security (ADR 003) |
| Full-horizon LightGBM or deep TS as sole forecaster | Fails the naïve MAE bar on multi-step weekly counts |
| RL for “continuous improvement” | Wrong problem class for case counts / photo labels (ADR 004) |

---

## 5. Forecast performance

### Case-only forecast baselines (naïve wins)

Without weather, **naïve is the champion**. LightGBM and ETS do not beat it on block MAE.

| Model | MAE | Beats naïve? |
|-------|----:|:-------------|
| **Naïve** | **12.95** | — |
| LightGBM (Δcases) | 16.18 | No |
| ETS | 26.79 | No |
| Seasonal-naïve | 35.60 | No |

Source: [`data/sample/baseline_vs_naive_comparison.csv`](data/sample/baseline_vs_naive_comparison.csv).

**Block MAE by model**

![Case-only block MAE by model](data/sample/module1_mae_by_model.png)

**MAE by forecast horizon** — LightGBM is close at week 1, then worsens sharply.

![Case-only MAE by horizon step](data/sample/module1_mae_by_horizon.png)

**Example (Colombo / COL)** — actual vs naïve / LightGBM / ETS at the latest origin:

![COL case-only point forecasts](data/sample/module1_point_forecasts_COL.png)

### Weather covariates + hybrid forecast (production champion)

Adding NASA POWER weather and restricting ML to **h=1** produces a small but real win over naïve.

| Model | MAE | Beats naïve? |
|-------|----:|:-------------|
| **hybrid_h1_naive** (COVID exclude) | **12.94** | **Yes** |
| Naïve | 12.95 | — |
| LightGBM + weather (all h) | 16.17 | No |
| Seasonal-naïve | 35.60 | No |

Source: [`data/sample/weather_vs_naive_comparison.csv`](data/sample/weather_vs_naive_comparison.csv). Decision: [ADR 007](https://github.com/TriAxis-Interactive/dengue-shared/blob/main/docs/decisions/007-module2-weather-hybrid-champion.md).

**Block MAE (hybrid wins)**

![Weather hybrid block MAE](data/sample/module2_mae_by_model.png)

**MAE by horizon** — the entire edge is at **h=1**; h≥2 matches naïve by design.

| h | Naïve | hybrid_h1_naive | LightGBM + weather | Seasonal-naïve |
|--:|------:|----------------:|-------------------:|---------------:|
| 1 | 11.08 | **11.04** | 11.05 | 32.32 |
| 2 | 13.32 | 13.32 | 15.77 | 35.83 |
| 3 | 14.67 | 14.67 | 17.35 | 35.77 |
| 4 | 12.73 | 12.73 | 20.51 | 38.49 |

![Weather hybrid MAE by horizon](data/sample/module2_mae_by_horizon.png)

**High-volume RDHS** (top quartile: COL, GAM, KAN, KAL, JAF, KUR, RAT) — hybrid still edges naïve:

| Model | MAE | Beats naïve? |
|-------|----:|:-------------|
| **hybrid_h1_naive** | **26.45** | **Yes** |
| Naïve | 26.47 | — |
| LightGBM + weather (all h) | 35.28 | No |

![Weather hybrid high-volume MAE by horizon](data/sample/module2_mae_high_volume_by_horizon.png)

**Example (COL)** — hybrid vs naïve vs full weather LightGBM:

![COL weather hybrid point forecasts](data/sample/module2_point_forecasts_COL.png)

### COVID interruption ablation

| Config | Hybrid MAE | vs naïve |
|--------|----------:|:---------|
| **Exclude 2020–2022 (promoted)** | **12.9378** | Beats |
| Ignore interruption | 12.9415 | Beats |
| Down-weight ×0.3 / ×0.1 | ~12.94 | Beats (worse than exclude) |

Table: [`data/sample/covid_interruption_ablation.csv`](data/sample/covid_interruption_ablation.csv).

### What the numbers mean in plain language

- Weekly dengue counts are largely **persistent** — last week is a strong forecast.  
- Weather-aware ML helps mainly for the **next week**.  
- Forcing ML out to week 4 **hurts** accuracy versus simply repeating the last count.  
- We therefore ship a **hybrid**, not “LightGBM everywhere.”

---

## 6. Publish forecasts to the dashboard

```bash
# Rebuild ForecastBatch JSON
uv run python -m dengue_ml.forecasting.export \
  --cases data/processed/weekly_cases_clean.csv \
  --weather data/processed/weekly_weather.csv \
  --out data/sample/forecast_batch_sample.json

# POST to backend (set .env from .env.example)
uv run python -m dengue_ml.forecasting.publish \
  --cases data/processed/weekly_cases_clean.csv \
  --weather data/processed/weekly_weather.csv
```

Sample payload: [`data/sample/forecast_batch_sample.json`](data/sample/forecast_batch_sample.json) (25 districts × 3 horizons).

### Weekly NDCU ingest, issuance and scoring

Training history stays on the local panel through 2026 W37. Validation and production weekly actuals come only from [NDCU Weekly Dengue Updates](https://www.dengue.health.gov.lk/weekly-report/). Poll them independently of the Sunday issue. Discover PDF links from the index; filenames are not stable. If a week is unavailable, keep it pending. Do not fill it from the local training series.

NDCU pages do not publish a release timestamp. Deadline replay therefore assumes Monday 00:00 Asia/Colombo after week close and labels that availability as simulated. Live scoring uses the first successful retrieval time.

```bash
uv run python -m dengue_ml.data.wer history
uv run python -m dengue_ml.data.ndcu poll
uv run python -m dengue_ml.data.ndcu snapshot
uv run python -m dengue_ml.forecasting.benchmark
uv run python -m dengue_ml.forecasting.benchmark --deadline
```

Production stays on a registered frozen model. Train and bootstrap are explicit. Issuance is allowed only on **Sunday 23:00–23:59 Asia/Colombo**. Default issue is a rehearsal; `--publish` is required to POST, and live scheduling is off until an operator enables it.

```bash
uv run python -m dengue_ml.forecasting.weekly train --version hybrid-h1-naive-w50 --kind hybrid_h1_naive
uv run python -m dengue_ml.forecasting.weekly bootstrap --version hybrid-h1-naive-w50
uv run python -m dengue_ml.forecasting.weekly weather
uv run python -m dengue_ml.forecasting.weekly issue
uv run python -m dengue_ml.forecasting.weekly score
uv run python -m dengue_ml.forecasting.weekly status
```

The active production version is `hybrid-h1-naive-w50`. Shadow a candidate with `issue --shadow VERSION`, compare, then `promote` or `rollback`. Do not promote from an incomplete NDCU window. Candidate training remains on the local panel through W37.

Scheduler examples: `scripts/cron_ops_daily.example.sh` / `.ps1` (`ndcu-poll`, `forecast-rehearsal`). Host cron must not pass `--publish` until promotion is explicitly authorised.

---

## 7. CNN habitat scoring — what the model does

Rationale and tradeoffs: [§4 Why we chose these models](#4-why-we-chose-these-models-tradeoffs--architecture).

### Problem

Citizen apps upload breeding-site photos. `dengue-ml` scores each **pending** image and returns an OpenAPI `CnnLabel`:

- `breeding_likely`  
- `breeding_unlikely`  
- `uncertain`  

### Inference order

1. **MobileNetV3** transfer model → `models/cnn_torch_v1.pt`  
2. Else **sklearn** RGB-histogram → `models/cnn_sklearn_v1.joblib`  
3. Else lightweight **Pillow heuristic**  

Loop: `GET /internal/ml/photos/pending` → score → `POST /internal/ml/cnn-results` (HTTP URL and/or S3).

```mermaid
flowchart LR
  P[Pending photo] --> T{Torch weights?}
  T -->|yes| TV[MobileNetV3]
  T -->|no| S{Sklearn?}
  S -->|yes| SK[RGB-hist model]
  S -->|no| H[Heuristic]
  TV --> R[CNN result + confidence]
  SK --> R
  H --> R
  R --> B[dengue-backend]
```

### Training data and HITL

- Bootstrap labels: Commons habitat categories under [`data/sample/cnn_labeled/`](data/sample/cnn_labeled/)  
- Reviews: [`data/sample/cnn_hitl_reviews.jsonl`](data/sample/cnn_hitl_reviews.jsonl)  
- Ops merges bootstrap + citizen reviews before torch retrain (`scripts/prepare_hitl_train_dir.py`)

### CNN performance (held-out test)

Same ImageFolder split for both models (`n_train=72`, `n_test=24`).

| Model | Accuracy | Notes |
|-------|---------:|-------|
| **Torch MobileNetV3** | **83.3%** | Preferred scorer |
| Sklearn RGB-histogram | 58.3% | Lightweight fallback |

Sklearn per-class (test): see [`data/sample/cnn_sklearn_v1_metrics.json`](data/sample/cnn_sklearn_v1_metrics.json). Torch summary: [`data/sample/cnn_torch_v1_metrics.json`](data/sample/cnn_torch_v1_metrics.json).

| Class (sklearn test) | Precision | Recall | F1 |
|----------------------|----------:|-------:|---:|
| breeding_likely | 0.67 | 0.50 | 0.57 |
| breeding_unlikely | 0.58 | 0.88 | 0.70 |
| uncertain | 0.50 | 0.38 | 0.43 |

**Interpretation:** torch clearly outperforms the histogram baseline on this sample. Labels are still partly Commons-bootstrap; accuracy should be re-checked as real citizen HITL volume grows.

Weights + checksums: [`models/MANIFEST.json`](models/MANIFEST.json), [`models/cnn_torch_v1.pt`](models/cnn_torch_v1.pt), [`models/cnn_sklearn_v1.joblib`](models/cnn_sklearn_v1.joblib).

### Run CNN locally

```bash
uv run python -m dengue_ml.cnn.train --backend torch --epochs 8 --data-dir data/sample/cnn_labeled
uv run python -m dengue_ml.cnn --ops-log data/processed/ops_daily.jsonl
uv run python scripts/ops_daily.py
uv run python scripts/ops_daily.py --hitl-pull --retrain-torch --skip-cnn
```

Host schedule examples: `scripts/cron_ops_daily.example.sh` / `.ps1`. CI template: `scripts/ops-scheduled.yml.example`.

---

## 8. Delivery status

| Area | Status |
|------|--------|
| Case panel + EDA + clean store | Done |
| Case-only forecast baselines vs naïve | Closed — **naïve wins** |
| Weather covariates + hybrid forecast | Closed — **hybrid beats naïve** |
| Forecast export / publish | Done on `main` |
| CNN pending → score → results | Done |
| Torch + sklearn artifacts | Shipped under `models/` |
| Ops env check + cron examples | Done |
| Weekly NDCU ingest / frozen issuance / ledger scoring | Implemented on `feat/forecast-weekly-feedback`; validation and production labels come from dengue.health.gov.lk |
| Live weekly schedule and model promotion | Off until explicitly enabled |

---

## Layout

```text
src/dengue_ml/
  data/           # preprocessing, features, NASA POWER weather
  forecasting/    # baselines, LightGBM, evaluate, export, publish
  cnn/            # photo scoring, train, S3 helpers
  utils/          # MAE / RMSE / MASE
scripts/          # ops_daily, HITL, cron examples, env check
notebooks/        # 01_eda · 02_baselines · 03_weather_covariates
data/sample/      # tracked metrics, plots, cnn_labeled, forecast sample
models/           # allowlisted production CNN weights + MANIFEST.json
```

---



## Pinned contract

**`dengue-shared` tag [`v0.1.3`](https://github.com/TriAxis-Interactive/dengue-aware-Sri-Lanka/tree/v0.1.3)** — use for `ForecastBatch`, `CnnLabel`, RDHS constants, login shapes, and additive alert triage fields ([ADR 014](https://github.com/TriAxis-Interactive/dengue-aware-Sri-Lanka/blob/v0.1.3/docs/decisions/014-openapi-v0.1.3-triage.md)).

## Python environment

```bash
cd dengue-ml
uv sync
uv run python -c "import dengue_ml, pandas; print(pandas.__version__)"
uv run --with jupyter jupyter lab   # kernel: Python (dengue-ml)
```

```bash
uv run python -m ipykernel install --user --name=dengue-ml --display-name="Python (dengue-ml)"
```

Source of truth: `pyproject.toml` + `uv.lock`.

### Rebuild processed inputs

```bash
uv run python -c "from pathlib import Path; from dengue_ml.data.preprocessing import build_processed_weekly_cases; r=Path('.'); build_processed_weekly_cases(r/'data/raw/srilanka_weekly_data.xlsx', r/'data/processed/weekly_cases_clean.csv', sample_path=r/'data/sample/weekly_cases_sample.csv')"

uv run python -c "from pathlib import Path; from dengue_ml.data.weather import build_processed_weekly_weather; build_processed_weekly_weather(Path('data/processed/weekly_cases_clean.csv'))"
```

## Local notes

- Put full extracts under `data/raw/` (gitignored); keep small samples and plots in `data/sample/`.  
- Production CNN weights under `models/` are allowlisted; other artifacts stay gitignored.  
- Copy `.env.example` → `.env`; never commit secrets.  
- Preflight: `uv run python scripts/check_prod_env.py --strict`.  
- If notebooks cannot `import dengue_ml`, select the **Python (dengue-ml)** kernel and re-run `uv sync`.
