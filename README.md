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

## Scaffold status

Folder layout and empty stubs are intentional. Implement training/inference here without changing other repos’ trees. Publish results only through `dengue-backend` `/internal/ml/*`.

## Team ownership

| GitHub | Role |
|--------|------|
| **ashmax77** | Sole primary owner of this repo |
| **ssg1113** | Does not edit ML training code; consumes results via backend + web/mobile |

Backend ML-side files: see `dengue-backend/README.md` (ashmax77). Org rules: `dengue-shared/CONTRIBUTING.md`.

## Pinned contract

Pin `dengue-shared` tag **`v0.1.0`** (or newer) for internal payload shapes and enums.

## Python environment (uv — isolated to this repo)

ML dependencies live **only** in `dengue-ml` via [uv](https://docs.astral.sh/uv/). The local `.venv/` is gitignored and does not affect `dengue-backend`, web, or mobile.

```bash
cd dengue-ml
uv sync                 # create/update .venv from pyproject.toml + uv.lock
uv add <package>        # add a runtime dependency
uv add --dev <package>  # add a notebook/dev dependency
```

Run tools inside the project env:

```bash
uv run python -c "import pandas; print(pandas.__version__)"
uv run --with jupyter jupyter lab   # notebooks; select kernel "Python (dengue-ml)"
```

One-time Jupyter kernel (already done if you followed setup once):

```bash
uv run ipython kernel install --user --name=dengue-ml --display-name="Python (dengue-ml)" --env VIRTUAL_ENV "$(pwd)/.venv"
```

On Windows PowerShell, use the absolute `.venv` path for `VIRTUAL_ENV` if `$(pwd)` is awkward.

**Source of truth:** `pyproject.toml` + `uv.lock`. Prefer `uv add` over editing `requirements.txt`.

## Local notes

- Put real datasets under `data/raw/` (gitignored); keep only tiny samples in `data/sample/` if needed.
- Do not commit model weights under `models/`.
- Copy env placeholders from `.env.example` when added; never commit secrets.
- Never install ML packages into the system Python or other repos’ envs for this work.
