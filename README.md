# AutoSense AI

Predictive-maintenance decision-support platform built on the NASA C-MAPSS turbofan engine degradation dataset.

> **Core rule:** ML predicts, the DB stores facts, the LLM only explains. Every number cited by the LLM must come from a tool call.

## Status

Currently building **Slice 1**: repo scaffold, FD001 Polars + Pandera ETL (Raw → Bronze → Silver → Gold), PostgreSQL 16 + pgvector schema, FastAPI v1 endpoints, and React Fleet Dashboard.

RAG, LangGraph agent, Redpanda streaming, and LoRA fine-tuning are intentionally deferred to later sprints. See [docs/PROGRESS.md](docs/PROGRESS.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

## Stack

- **Data / ETL:** Python 3.12, Polars, Pandera, Parquet (`pyarrow`)
- **Database:** PostgreSQL 16 + `pgvector`
- **Backend API:** FastAPI, Pydantic, SQLAlchemy 2, `psycopg`
- **LLM Interface:** Google Gemini via `google-genai` SDK (`backend/llm/`) — configured via `GEMINI_API_KEY` and `GEMINI_MODEL`
- **Frontend:** Vite, React, TypeScript, Tailwind CSS, shadcn/ui primitives, Recharts
- **Planned (later sprints):** XGBoost/LightGBM, SHAP, MLflow, LangGraph, Langfuse, Redpanda

## Quick Start (Slice 1)

```bash
cp .env.example .env
make up        # start Postgres 16 + pgvector
make setup     # install backend (uv) and frontend (npm) deps
make etl       # download FD001, run Bronze/Silver/Gold ETL, load Postgres
make dev       # start FastAPI (:8000) and Vite (:5173)
```

### Windows PowerShell (without `make`)

```powershell
Copy-Item .env.example .env
docker compose up -d postgres
uv sync --directory backend
npm --prefix frontend install
uv run --directory backend python -m etl.download_cmapss
uv run --directory backend python -m etl.pipeline
uv run --directory backend python -m etl.load_db
# Terminal 1 (API)
uv run --directory backend uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
# Terminal 2 (Frontend)
npm --prefix frontend run dev
```

## API Endpoints (v1)

- `GET /health` — liveness check
- `GET /api/v1/fleet/summary` — status counts (`healthy`, `warning`, `critical`, `unscored`, `capped_rul_count`)
- `GET /api/v1/engines` — list engines with dataset, split, status, last cycle, and latest prediction summary
- `GET /api/v1/engines/{engine_id}` — single engine detail
- `GET /api/v1/engines/{engine_id}/prediction` — latest stored RUL (`125+` cap flag), anomaly score, and health index
- `GET /api/v1/engines/{engine_id}/explanation` — latest stored SHAP top-k feature attributions and caption
- `GET /api/v1/engines/{engine_id}/telemetry` — ordered sensor readings for an engine

## Metrics (from completed MLflow runs — zero fabricated numbers)

**RUL Model Benchmark — NASA C-MAPSS FD001 (`RUL_CLIP=125`, `ROLLING_WINDOW=30`, git `f7b7d14`)**

| Model | `s6` | Val RMSE (all) | Val MAE (all) | Val NASA Score | MLflow Run ID |
|---|---|---|---|---|---|
| `linear_regression` | keep | 20.3108 | 15.5296 | 34844.67 | `ee9f2a291f6245448f29fcafb95e78d4` |
| `linear_regression` | drop | 20.2509 | 15.4097 | 34420.41 | `45bff3df600c44098e8a2fee1f1f178b` |
| `random_forest` | keep | 19.1602 | 13.9433 | 50273.07 | `c23becdecf92454b99ff4ac08e5eb52d` |
| `random_forest` | drop | 19.1736 | 13.9374 | 50465.45 | `ca76abc3cbab4545924a70d681ab6047` |
| `xgboost` | keep | 18.3555 | 13.3180 | 37357.76 | `3a6b191a1fb844b1a73eaad068aad382` |
| `xgboost` | drop | 18.4124 | 13.2573 | 40444.07 | `e7623a38daec417491991be5e80a2db0` |
| **`lightgbm` (winner)** | **keep** | **18.3538** | **13.2262** | **40065.78** | `4974f65507ca4eb6a12d934ee4dc3f34` |
| `lightgbm` | drop | 18.4308 | 13.2990 | 39751.13 | `5cd7717b8348496cb8a800f5395739a4` |

**Final Refit (`lightgbm__keep_s6`, all 100 train engines) — Official FD001 Test Set (100 last cycles vs `RUL_FD001.txt`)**

| Metric | Value (clipped 125 target) | Value (raw unclipped) | MLflow Run ID |
|---|---|---|---|
| Test RMSE | **16.2155** | 17.4972 | `4ee57db2283f43239d41262c21d2c87c` |
| Test MAE | **11.9438** | 13.0138 | `4ee57db2283f43239d41262c21d2c87c` |
| Test NASA Asymmetric Score | **563.45** | 612.10 | `4ee57db2283f43239d41262c21d2c87c` |

**Anomaly Detection (train early-life `cycle <= 30` only; early-vs-late separation sanity check)**

| Model | Early vs Late ROC-AUC | Mean Score Gap | MLflow Run ID |
|---|---|---|---|
| **`isolation_forest` (primary)** | 0.9922 | 0.1599 | `777583b5a4044d96aca8b89f607472a9` |
| `one_class_svm` | 0.9979 | 8.4242 | `ecd2ae977d4d4f42a2bbf710fe4c12aa` |

**Deferred sprint metrics (placeholders)**

| Metric | Value | Notes |
|---|---|---|
| RAG Recall@5 | `TBD` | Sprint 4 (not implemented) |
| Agent Tool Success Rate | `TBD` | Sprint 5-6 (not implemented) |
| API p95 Latency | `TBD` | Sprint 8 (not benchmarked yet) |

## Repository Layout

```
backend/          Python 3.12 package: ETL, DB models, FastAPI, LLM interface, tests
frontend/         Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts
data/
  raw/            Gitignored NASA C-MAPSS raw files
  bronze/         Gitignored validated raw Parquet
  silver/         Gitignored cleaned Parquet (constant sensors dropped)
  gold/           Gitignored rolling-window feature + clipped RUL Parquet
  metadata/       Committed split metadata and sensor audit stats
notebooks/        Exploratory & modeling notebooks (future sprints)
docs/             DECISIONS.md (ADR log) and PROGRESS.md (sprint checklist)
```
