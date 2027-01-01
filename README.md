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
- `GET /api/v1/engines` — list engines with dataset, split, status, and last cycle
- `GET /api/v1/engines/{engine_id}` — single engine detail
- `GET /api/v1/engines/{engine_id}/telemetry` — ordered sensor readings for an engine

## Metrics (placeholders — populated only after real experiment runs)

| Metric | Value | Notes |
|---|---|---|
| FD001 RUL RMSE | `TBD` | Sprint 2 (no model trained yet) |
| FD001 RUL MAE | `TBD` | Sprint 2 (no model trained yet) |
| Anomaly Precision | `TBD` | Sprint 2 (no model trained yet) |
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
