# AutoSense AI — Full Implementation Plan

*Prepared Sept 2026 — based on Engineering Plan + shadcn/ui design reference*

---

## Overview

A predictive maintenance decision-intelligence platform for aerospace/industrial equipment.
Built on the NASA C-MAPSS dataset with a full ML → streaming → RAG → LangGraph agent → React dashboard stack.
This plan covers the complete repository scaffold, service architecture, data models, and all 6 UI screens.

---

## Architecture at a Glance

```
NASA C-MAPSS Data
       ↓
[Polars ETL → Bronze/Silver/Gold]
       ↓
[PostgreSQL + Parquet (pyarrow)]  ←→  [pgvector (RAG docs)]
       ↓
[XGBoost/LightGBM RUL] + [Isolation Forest Anomaly] + [SHAP]
       ↓
[Redpanda → Telemetry Replay → Real-time Inference]
       ↓
[LangGraph Agent: Router → Tools → Decision → Human-Approval]
       ↓
[FastAPI REST + SSE]
       ↓
[React + TypeScript + shadcn/ui + Recharts Dashboard]
       ↓
[Langfuse (AI traces) + Prometheus/Grafana (infra)]
```

---

## Proposed Repository Structure

```
autosense-ai/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── deploy.yml
├── data/
│   ├── raw/                    # NASA C-MAPSS (gitignored)
│   ├── bronze/                 # validated raw parquet
│   ├── silver/                 # cleaned/featured parquet
│   └── gold/                   # ML-ready datasets
├── docs/
│   ├── architecture.md
│   └── rag-sources.md
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_comparison.ipynb
├── services/
│   ├── ingestion/              # ETL pipeline (Polars + Pandera)
│   │   ├── pipeline.py
│   │   ├── validators.py
│   │   └── tests/
│   ├── ml/                     # RUL + anomaly + SHAP
│   │   ├── rul_model.py
│   │   ├── anomaly_model.py
│   │   ├── explainer.py
│   │   ├── health_index.py
│   │   └── tests/
│   ├── streaming/              # Redpanda producer/consumer
│   │   ├── producer.py
│   │   ├── consumer.py
│   │   └── replay.py
│   ├── rag/                    # Document ingestion + pgvector
│   │   ├── ingestor.py
│   │   ├── retriever.py
│   │   └── reranker.py
│   ├── agent/                  # LangGraph decision engine
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── tools.py
│   │   ├── state.py
│   │   └── tests/
│   └── api/                    # FastAPI backend
│       ├── main.py
│       ├── routers/
│       │   ├── engines.py
│       │   ├── predictions.py
│       │   ├── agent.py
│       │   └── observability.py
│       ├── models/
│       │   └── schemas.py
│       └── tests/
├── frontend/                   # React + TypeScript + shadcn/ui
│   ├── src/
│   │   ├── components/
│   │   │   ├── ui/             # shadcn primitives
│   │   │   ├── fleet/
│   │   │   ├── engine/
│   │   │   ├── explainability/
│   │   │   ├── investigator/
│   │   │   ├── recommendation/
│   │   │   └── observability/
│   │   ├── pages/
│   │   ├── hooks/
│   │   ├── lib/
│   │   └── types/
│   ├── public/
│   └── vite.config.ts
├── infra/
│   ├── docker-compose.yml
│   ├── docker-compose.prod.yml
│   ├── prometheus/
│   │   └── prometheus.yml
│   └── grafana/
│       └── dashboards/
├── scripts/
│   ├── download_cmapss.py
│   └── seed_db.py
├── mlflow/
├── pyproject.toml
├── .env.example
└── README.md
```

---

## User Review Required

> [!IMPORTANT]
> **LLM Provider for Agent:** Use Claude API (Sonnet-class) or a locally-served open model via Ollama/vLLM? This affects `.env` config and inference costs.

> [!IMPORTANT]
> **Frontend Framework:** The plan defaults to Vite + React + TypeScript. Do you want `create-vite` or `Next.js` (App Router)? Vite is simpler for a portfolio; Next.js adds SSR.

> [!NOTE]
> **LoRA Base Model (Sprint 7):** GPU available locally, or should we target Google Colab / Replicate for the fine-tuning experiment?

> [!NOTE]
> **AWS Deployment Scope (Sprint 10):** Suggestion: FastAPI on ECS Fargate + RDS PostgreSQL + S3 for Parquet. Redpanda stays local/dev only. Confirm?

---

## Proposed Changes (Sprint by Sprint)

### Sprint 1 — Data Engineering

#### [NEW] `services/ingestion/pipeline.py`
- Polars-based Bronze → Silver → Gold ETL
- Pandera schema validation at each layer
- C-MAPSS sensor renaming, normalization, RUL label generation

#### [NEW] `services/ingestion/validators.py`
- Pandera schemas: null checks, range checks, sensor bounds per FD subset

#### [NEW] `scripts/download_cmapss.py`
- Download + unzip NASA C-MAPSS FD001-FD004 into `data/raw/`

#### [NEW] `infra/docker-compose.yml`
- PostgreSQL 16 + pgvector extension
- Redpanda (single-binary, no ZooKeeper/JVM)
- MLflow tracking server
- Langfuse server

---

### Sprint 2 — ML Models

#### [NEW] `services/ml/rul_model.py`
- Rolling window feature engineering (window = 30 cycles)
- Baseline: Linear Regression
- Primary: XGBoost / LightGBM (MLflow experiment tracking)
- Stretch: LSTM / Temporal CNN comparison entry

#### [NEW] `services/ml/anomaly_model.py`
- Isolation Forest (primary)
- One-Class SVM + Autoencoder comparison
- Scores stored per engine/cycle in PostgreSQL

#### [NEW] `services/ml/explainer.py`
- SHAP TreeExplainer for XGBoost/LightGBM
- Feature attribution dict stored as JSONB per prediction

#### [NEW] `services/ml/health_index.py`
- Composite 0-100 health score from RUL + anomaly score

---

### Sprint 3 — Streaming

#### [NEW] `services/streaming/producer.py`
- Redpanda producer: replay C-MAPSS cycles as Kafka messages

#### [NEW] `services/streaming/consumer.py`
- Consumer: trigger real-time inference on each cycle, write results to DB

#### [NEW] `services/streaming/replay.py`
- CLI tool: start/stop/pause telemetry replay at configurable speed

---

### Sprint 4 — RAG Knowledge Base

#### [NEW] `services/rag/ingestor.py`
- PDF/HTML ingestion from NASA PHM, FAA/EASA docs, arXiv papers
- Chunking → embedding model → pgvector upsert

#### [NEW] `services/rag/retriever.py`
- Hybrid retrieval: pgvector HNSW + Postgres FTS
- Returns top-k chunks with metadata

#### [NEW] `services/rag/reranker.py`
- Cross-encoder reranking of retrieved chunks
- Returns scored results with source citations

---

### Sprint 5-6 — LangGraph Agent

#### [NEW] `services/agent/state.py`
- TypedDict state: engine_id, query, rul_result, anomaly_result, shap_result, retrieved_docs, decision, confidence, approval_required

#### [NEW] `services/agent/nodes.py`
- `fetch_telemetry` node
- `fetch_rul` node
- `fetch_anomaly` node
- `fetch_shap` node
- `retrieve_knowledge` node (calls RAG retriever)
- `generate_decision` node (LLM with structured output + citations)
- `human_approval` node (conditional, blocks on confidence < threshold)

#### [NEW] `services/agent/graph.py`
- LangGraph StateGraph: Router → tool nodes → decision → conditional approval
- Checkpointed with Postgres backend
- Compiled with `interrupt_before=["human_approval"]`

#### [NEW] `services/agent/tools.py`
- LangChain tool wrappers for each node's external calls

---

### Sprint 7 — LoRA/QLoRA Fine-tuning

#### [NEW] `notebooks/07_lora_finetuning.ipynb`
- Dataset prep from RAG corpus + C-MAPSS QA pairs
- LoRA/QLoRA fine-tuning on 7-8B open-weights model (Mistral/Llama)
- Evaluation: base vs RAG vs fine-tuned on held-out PHM questions

---

### Sprint 8 — Observability

#### [NEW] `services/api/middleware/langfuse_trace.py`
- FastAPI middleware: instrument every agent call with Langfuse traces
- Capture: token usage, retrieval scores, tool call success/failure, latency

#### [MODIFY] `services/agent/graph.py`
- Add Langfuse callback handler to all LangGraph nodes

#### [NEW] `infra/prometheus/prometheus.yml`
- Scrape FastAPI `/metrics` endpoint
- Alert rules: latency p95 > 2s, tool failure rate > 5%

---

### Sprint 9 — FastAPI + React Dashboard

#### [NEW] `services/api/main.py`
- FastAPI app with versioned prefix `/api/v1`
- CORS, lifespan hooks for DB pool + Redpanda consumer

#### [NEW] `services/api/routers/engines.py`
- `GET /engines` — fleet list with status, RUL, anomaly badge
- `GET /engines/{id}` — engine detail
- `GET /engines/{id}/rul` — RUL history
- `GET /engines/{id}/anomaly` — anomaly scores
- `GET /engines/{id}/sensors` — sensor time-series
- `GET /engines/{id}/health` — health index
- `GET /engines/{id}/explanation` — SHAP attributions

#### [NEW] `services/api/routers/agent.py`
- `POST /agent/investigate` — trigger LangGraph run, return run_id
- `GET /agent/investigate/{run_id}/stream` — SSE stream of node events

#### [NEW] `services/api/routers/observability.py`
- `GET /observability/summary` — Langfuse + Prometheus aggregated metrics

#### [NEW] `frontend/src/` — Full React app (see UI Design section below)

---

### Sprint 10 — Docker + CI/CD + Docs

#### [MODIFY] `infra/docker-compose.yml`
- Multi-service: postgres, redpanda, mlflow, langfuse, api, frontend, prometheus, grafana

#### [NEW] `.github/workflows/ci.yml`
- Python: pytest + ruff + mypy
- Frontend: vitest + eslint

#### [NEW] `README.md`
- Architecture diagram, sprint log, placeholder metrics table (fill after running experiments)

---

## UI Design Specification

### Design System

**Design language:** Industrial-technical ops-center, not consumer SaaS.
Dark mode by default. Status colors reserved exclusively for health states — never decorative.

**Color Tokens (CSS variables for shadcn/ui):**

| Token | Value | Usage |
|---|---|---|
| `--background` | `#0B0E14` | Page base |
| `--surface` | `#131722` | Cards/panels |
| `--border` | `#1E2433` | Subtle borders |
| `--text-primary` | `#E8EAF0` | Main text |
| `--text-muted` | `#6B7280` | Labels/secondary |
| `--status-healthy` | `#22C55E` | Health ONLY |
| `--status-warning` | `#F59E0B` | Warning ONLY |
| `--status-critical` | `#EF4444` | Critical ONLY |
| `--accent` | `#3B82F6` | Interactive elements ONLY |

**Typography:**
- `JetBrains Mono` — all numeric telemetry, IDs, sensor readings
- `Inter` — all labels, prose, captions

**Components (shadcn/ui):** Card, Badge, Table, Dialog, Tabs, ScrollArea, Tooltip
**Custom:** SparklineChart (Recharts), GaugeChart (SVG radial), StepTrace (SSE-driven)

---

### Screen 1: Fleet Dashboard (`/`)

**Top Row — 3 Status Tiles (live from DB):**
```
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│  ● HEALTHY      │  │  ◐ WARNING      │  │  ✕ CRITICAL     │
│       82        │  │       14        │  │       4         │
│    engines      │  │    engines      │  │    engines      │
└─────────────────┘  └─────────────────┘  └─────────────────┘
```

**Main Table (sortable, filterable — this table IS the product):**

| ID | RUL (cycles) | Health | Last Anomaly | Status | 20-cycle Trend |
|---|---|---|---|---|---|
| FD001 | 143 | 87/100 | 2h ago | ● HEALTHY | sparkline |
| FD042 | 28 | 41/100 | 15min ago | ◐ WARNING | sparkline |

- Click row → Engine Detail
- Data source: `GET /api/v1/engines`

---

### Screen 2: Engine Detail (`/engine/:id`)

**2-column layout:**

**Left — Sensor Time-Series (Recharts LineChart):**
- Multi-select sensor overlay (checkboxes: s1-s21)
- Cycle on X-axis
- Warning threshold bands in `--status-warning`

**Right — 3 Stacked Cards:**
```
RUL ESTIMATE       143 cycles  ↓  [progress bar]
ANOMALY STATUS     ● LOW   Score: 0.12
HEALTH INDEX       [radial gauge 0-100]  87
```

- All data from live API — never hardcoded in frontend

---

### Screen 3: Explainability (`/engine/:id/explain`)

**Horizontal SHAP Bar Chart (Recharts):**
- Feature names on Y-axis, SHAP magnitude on X-axis
- Positive (risk-increasing) → `--status-warning`
- Negative (protective) → `--accent`

**Auto-generated caption:**
> *"Sensor 11 (s11) and Sensor 4 (s4) are the largest contributors to this RUL estimate."*

- Caption from API: `GET /api/v1/engines/{id}/explanation`

---

### Screen 4: AI Investigator (`/investigate`)

**The "proof of real agent" screen — tool-call trace is impossible to miss.**

**Input:** Engine selector dropdown + free-text query field

**Agent Trace Panel (SSE-streamed, real-time):**
```
┌──────────────────────────────────────────────────────┐
│  ✓  Telemetry fetched      FD042, cycle 312          │
│  ✓  RUL retrieved          28 cycles remaining       │
│  ✓  Anomaly checked        Score: 0.74 — HIGH        │
│  ✓  SHAP loaded            s4, s11 top contributors  │
│  ✓  Knowledge retrieved    3 docs (FAA AD-2024-15…)  │
│  ▸  Generating decision…                             │
└──────────────────────────────────────────────────────┘
```

- Steps appear in real-time via `GET /api/v1/agent/investigate/{run_id}/stream` (SSE)
- Animated chevron on active step
- Structured conclusion rendered below trace

---

### Screen 5: Maintenance Recommendation (`/recommendation/:runId`)

**Structured card report — NOT a chat bubble:**

```
MAINTENANCE RECOMMENDATION
Engine FD042  |  Generated: 2026-09-03 14:32 UTC
─────────────────────────────────────────────────
RISK LEVEL          ██████████  CRITICAL
─────────────────────────────────────────────────
EVIDENCE
• RUL: 28 cycles (below 30-cycle safety threshold)
• Anomaly score: 0.74 (HIGH — s4 degradation pattern)
• SHAP: s11 variance +2.3σ above fleet median
─────────────────────────────────────────────────
RETRIEVED SOURCES
  › FAA AD-2024-15 — Turbofan HPC Inspection [p.4]
  › NASA/TM-2008-215608 — CMAPSS Fault Modes [p.12]
─────────────────────────────────────────────────
RECOMMENDED ACTION
Schedule HPC borescope inspection within next 20
operational cycles. Ground if RUL drops below 10.
─────────────────────────────────────────────────
CONFIDENCE          ████████░░  78%
⚠ Human review recommended (confidence < 80%)
```

---

### Screen 6: Observability (`/observability`)

**Metrics Cards Row:**

| Agent Latency | RAG Latency | Token Usage | Tool Failures | Retrieval Score |
|---|---|---|---|---|
| p50: 1.2s / p95: 2.8s | 340ms / 890ms | 12.4k/day | 2 (24h) | 0.74 avg |

- Source: `GET /api/v1/observability/summary` (Langfuse + Prometheus)
- "Open Grafana Dashboard →" button (links to real Grafana, not reimplemented)

---

## Database Schema (PostgreSQL + pgvector)

```sql
CREATE TABLE engines (
  id         VARCHAR(20) PRIMARY KEY,
  dataset    VARCHAR(10) NOT NULL,
  status     VARCHAR(20) NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE sensor_readings (
  id        BIGSERIAL PRIMARY KEY,
  engine_id VARCHAR(20) REFERENCES engines(id),
  cycle     INT NOT NULL,
  op1 FLOAT, op2 FLOAT, op3 FLOAT,
  s1  FLOAT, s2  FLOAT, s3  FLOAT, s4  FLOAT, s5  FLOAT,
  s6  FLOAT, s7  FLOAT, s8  FLOAT, s9  FLOAT, s10 FLOAT,
  s11 FLOAT, s12 FLOAT, s13 FLOAT, s14 FLOAT, s15 FLOAT,
  s16 FLOAT, s17 FLOAT, s18 FLOAT, s19 FLOAT, s20 FLOAT, s21 FLOAT,
  recorded_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE predictions (
  id            BIGSERIAL PRIMARY KEY,
  engine_id     VARCHAR(20) REFERENCES engines(id),
  cycle         INT NOT NULL,
  rul_pred      FLOAT NOT NULL,
  anomaly_score FLOAT NOT NULL,
  health_index  FLOAT NOT NULL,
  shap_values   JSONB,
  model_version VARCHAR(50),
  predicted_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE agent_runs (
  id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  engine_id  VARCHAR(20) REFERENCES engines(id),
  query      TEXT,
  state      JSONB,
  decision   JSONB,
  confidence FLOAT,
  approved   BOOLEAN,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE rag_documents (
  id         BIGSERIAL PRIMARY KEY,
  source     TEXT NOT NULL,
  chunk_text TEXT NOT NULL,
  embedding  VECTOR(1536),
  metadata   JSONB,
  created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX ON rag_documents USING hnsw (embedding vector_cosine_ops);
```

---

## Verification Plan

### Automated Tests

```bash
# Python services
pytest services/ -v --cov=services

# Frontend
cd frontend && npx vitest run

# API integration
pytest services/api/tests/ -v -m integration

# Lint
ruff check . && mypy services/
cd frontend && npx eslint src/
```

### Manual Verification

| Sprint | Verification |
|---|---|
| 1 | ETL pipeline runs; Bronze/Silver/Gold Parquet files exist; Pandera reports clean |
| 2 | MLflow UI shows tracked experiments; RMSE/MAE on FD001 test set logged |
| 3 | Redpanda + consumer running; live predictions appear in DB in real-time |
| 4 | RAG retrieval returns docs with citations for a PHM query |
| 5-6 | LangGraph agent completes full investigation run; SSE stream visible in DevTools |
| 7 | Notebook shows base vs RAG vs fine-tuned comparison table (real numbers) |
| 8 | Langfuse UI shows token traces; Grafana shows latency/error metrics |
| 9 | All 6 screens load against live FastAPI dev server with real data |
| 10 | `docker compose up` starts all 8 services; CI green on push |
