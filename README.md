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
- `GET /api/v1/knowledge/documents` — list indexed open-access RAG documents with licenses
- `GET /api/v1/knowledge/search?q=...&k=5&mode=hybrid_rerank` — retrieve chunks (`vector | text | hybrid_rrf | hybrid_rerank`) with scores & license metadata

## Metrics (exported to committed JSON — zero fabricated numbers)

All Sprint 2 numbers are committed in [`results/sprint2_metrics.json`](results/sprint2_metrics.json) (not trapped inside a local-only MLflow DB). Reproduce them with:

```bash
uv run --directory backend python -m ml.train_rul
uv run --directory backend python -m ml.train_anomaly
uv run --directory backend python -m ml.sprint2_cleanup
```

### Headline Test Metrics — Official FD001 Test Set (100 last cycles vs raw `RUL_FD001.txt`)

Model: `lightgbm__keep_s6` (refit on all 100 train engines after val selection; training target clipped at `125` cycles).

| Metric | Raw RUL (headline) | Clipped-125 RUL (secondary) |
|---|---|---|
| **RMSE** | **17.4972** | 16.2155 |
| **MAE** | **13.0138** | 11.9438 |
| **NASA Asymmetric Score** | **612.10** | 563.45 |

### Robustness Check — 5-Fold `GroupKFold` (by `engine_id`, clipped-125 target)

| Model | `s6` | RMSE (mean ± std) | MAE (mean ± std) |
|---|---|---|---|
| `lightgbm` | keep | 17.1791 ± 0.7201 | 12.2891 ± 0.8219 |
| `lightgbm` | drop | 17.1902 ± 0.7967 | 12.3219 ± 0.8535 |
| `xgboost` | keep | 17.1068 ± 0.8357 | 12.3144 ± 0.8716 |
| `xgboost` | drop | 17.1107 ± 0.8641 | 12.2963 ± 0.8576 |

*Finding:* LightGBM vs. XGBoost and `s6` keep vs. drop are **within 1 standard deviation** (`±0.72–0.86` cycles) — no measurable difference (`D-019`, `D-021`).

### Held-Out Anomaly Evaluation (100 unseen FD001 test engines vs raw true RUL)

| Model | Last-Cycle Spearman `ρ` | `p`-value | All-Cycle Spearman `ρ` |
|---|---|---|---|
| **`isolation_forest` (primary)** | **-0.7911** | `1.20e-22` | -0.2777 |
| `one_class_svm` | -0.7933 | `7.59e-23` | -0.2791 |

*Note:* `Health Index` (70% RUL + 30% anomaly) is **heuristic, not validated** against real failure economics (`D-015`).

### Deferred Sprint Metrics (placeholders)

| Metric | Value | Notes |
|---|---|---|
| Agent Tool Success Rate | `TBD` | Sprint 5-6 (not implemented) |
| API p95 Latency | `TBD` | Sprint 8 (not benchmarked yet) |

## Sprint 4 — RAG Retrieval Metrics (`results/sprint4_retrieval.json`)

Corpus: **26 license-verified open-access PDFs** ([`docs/SOURCES.md`](docs/SOURCES.md)), `585` chunks (`words=600, overlap=90`, selected strictly on tuning split), embeddings `BAAI/bge-small-en-v1.5` (384-dim, local), reranker `BAAI/bge-reranker-base` (CPU), FTS v2 (`AND`-first `websearch_to_tsquery` + coverage/title/length-norm OR fallback).

**Tuning Split (`eval/retrieval_tune.jsonl`, `n=20`) — Chunk Ablation**

| Chunk Config | Mode | R@5 (doc+page) | MRR@5 (doc+page) | R@5 (doc) | MRR@5 (doc) |
|---|---|---|---|---|---|
| `420/65` (750 chunks) | `vector` | 16/20 (0.8000) | 0.6850 | 20/20 (1.0000) | 0.9167 |
| `420/65` (750 chunks) | `text` (FTS v2) | 17/20 (0.8500) | 0.7333 | 20/20 (1.0000) | 0.9250 |
| `420/65` (750 chunks) | `hybrid_rrf` | 19/20 (0.9500) | 0.7725 | 20/20 (1.0000) | 0.9500 |
| `420/65` (750 chunks) | `hybrid_rerank` | 19/20 (0.9500) | 0.7833 | 20/20 (1.0000) | 0.9417 |
| `600/90` (585 chunks) | `vector` | 16/20 (0.8000) | 0.6917 | 20/20 (1.0000) | 0.9667 |
| `600/90` (585 chunks) | `text` (FTS v2) | 17/20 (0.8500) | 0.6750 | 20/20 (1.0000) | 0.9000 |
| `600/90` (585 chunks) | `hybrid_rrf` | 18/20 (0.9000) | 0.7500 | 20/20 (1.0000) | 1.0000 |
| **`600/90` (selected)** | **`hybrid_rerank`** | **19/20 (0.9500)** | **0.8583** | **20/20 (1.0000)** | **0.9667** |

**Untouched Held-Out Split (`eval/retrieval_heldout.jsonl`, `n=10`, `600/90`, no re-tuning)**

| Mode | R@5 (doc+page) | MRR@5 (doc+page) | R@5 (doc) | MRR@5 (doc) |
|---|---|---|---|---|
| `vector` | **10/10 (1.0000)** | 0.7167 | 10/10 (1.0000) | 1.0000 |
| `text` (FTS v2) | 9/10 (0.9000) | 0.6450 | 10/10 (1.0000) | 1.0000 |
| `hybrid_rrf` | **10/10 (1.0000)** | 0.7450 | 10/10 (1.0000) | 1.0000 |
| `hybrid_rerank` | 9/10 (0.9000) | **0.8250** | 10/10 (1.0000) | 1.0000 |

*Honest verdict (`D-025`):* On tuning (`n=20`), `hybrid_rrf` clearly beat `vector` (`18/20` vs `16/20`, MRR `0.7500` vs `0.6917`). On untouched held-out (`n=10`), `hybrid_rrf` tied `vector` on R@5 (`10/10`) with `+0.0283` MRR (`0.7450` vs `0.7167`), and `hybrid_rerank` boosted MRR by `+0.1083` (`0.8250` vs `0.7167`) while missing 1 question in R@5 (`9/10`). With `n=10`, 1 question = `0.1000` R@5. No re-tuning was performed on held-out.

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
