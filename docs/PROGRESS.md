# AutoSense AI — Progress Tracker

- **Last updated:** 2027-01-01
- **Current sprint:** Slice 1 (Scaffold → FD001 ETL → FastAPI v1 → React Fleet Dashboard)
- **Next 3 actions:**
  1. Build dark ops-center React Fleet Dashboard consuming real FastAPI v1 endpoints.
  2. Start Docker Desktop daemon and verify `docker compose up -d postgres` + `etl.load_db`.
  3. Verify `make dev` / PowerShell equivalent shows live FD001 engines from Postgres in the browser.

---

## Slice 1 — Foundation & Vertical Slice (FD001)

### Repo Scaffold & Tracking
- [x] Inspect host tools (git, uv, Python 3.12.13, node v24, npm 11, Docker Compose v5.7; `make` absent) — verified via terminal check
- [x] Scaffold repo (`backend/`, `frontend/`, `data/`, `notebooks/`, `docker-compose.yml`, `Makefile`, `.env.example`, `.gitignore`, `README.md`, `backend/llm/`) — verified with `uv sync --directory backend --python 3.12` and `ruff check .` (passed)
- [x] Initialize `docs/DECISIONS.md` and `docs/PROGRESS.md` in git — committed in scaffold commit

### Sprint 1 — FD001 Data Engineering (Polars + Pandera + Postgres)
- [x] Download script for NASA C-MAPSS FD001 (`backend/etl/download_cmapss.py`) — ran and downloaded `train_FD001.txt` (20,631 lines), `test_FD001.txt` (13,096 lines), `RUL_FD001.txt` (100 lines)
- [x] Polars ETL: Raw → Bronze → Silver → Gold Parquet (`backend/etl/pipeline.py`) — ran and produced all 6 Parquet files (gitignored)
- [x] Pandera schema validation at Bronze, Silver, and Gold layers (`backend/etl/schemas.py`) — verified during live FD001 run + unit tests
- [x] Drop constant/near-constant sensors and document real variance audit in `DECISIONS.md` (`D-006`) & `data/metadata/fd001_metadata.json` — dropped `op3`, `s1`, `s5`, `s10`, `s16`, `s18`, `s19`; kept 15 sensors including `s6`
- [x] Rolling-window features (window=30) + clipped RUL labels (cap=125) in Gold — verified by `test_gold_clips_rul_and_computes_rolling_features` and live FD001 run
- [x] Commit splits/metadata only (`data/metadata/`), keep raw CSVs and Parquet gitignored — verified via `git status`
- [x] Pandera validation tests (`backend/tests/test_etl_schemas.py`) — 8/8 passed via `pytest`
- [ ] Load engines & sensor readings into PostgreSQL 16 + pgvector

### Sprint 9 (Slice 1 subset) — FastAPI v1
- [x] SQLAlchemy models + `backend/db/init.sql` (Postgres 16 + pgvector) — `ruff check .` passed; ORM verified via SQLite test suite (Postgres DDL not yet executed because Docker daemon is down)
- [x] `GET /api/v1/engines` — verified via `test_list_engines_endpoint` (passed)
- [x] `GET /api/v1/engines/{id}` — verified via `test_get_engine_detail_endpoint` (passed, including 404)
- [x] `GET /api/v1/engines/{id}/telemetry` — verified via `test_get_engine_telemetry_endpoint` (passed, including sensor filter, 422, and 404)
- [x] API tests (`backend/tests/test_api_engines.py`) — 4/4 passed via `pytest -v` (12/12 total backend tests passed)

### Sprint 9 (Slice 1 subset) — React Fleet Dashboard
- [ ] Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts setup
- [ ] Dark ops-center Fleet Dashboard consuming real FastAPI endpoints (no hardcoded JSON)
- [ ] Engine telemetry detail view (Recharts) consuming `/api/v1/engines/{id}/telemetry`
- [ ] Frontend build & lint pass

### End-to-End Verification
- [ ] `docker compose up -d postgres` healthy
- [ ] `make etl` / PowerShell equivalent loads FD001 into Postgres
- [ ] `make dev` / PowerShell equivalent shows real FD001 engines in browser

---

## In progress
- Scaffolding repository and tracking documents (Commit 1).

## Blocked
- Docker daemon (`dockerDesktopLinuxEngine`) is not running on host; `docker compose up` cannot be verified until Docker Desktop is started.
- `make` CLI is not installed on host Windows shell; PowerShell equivalents are documented in `README.md`.

## Known issues / tech debt
- Slice 1 engines have no ML predictions yet; `status` will be reported honestly (e.g., `unscored`) until Sprint 2 trains RUL/anomaly models.
- `shadcn_ui - The Foundation for your Design System.html` (86 MB) sits in repo root and is gitignored (kept untouched locally).

## Not started
- Sprint 2: ML models (XGBoost/LightGBM RUL, Isolation Forest anomaly, SHAP, MLflow)
- Sprint 3: Streaming (Redpanda producer/consumer/replay)
- Sprint 4: RAG knowledge base (`pgvector` hybrid retrieval + reranker)
- Sprint 5-6: LangGraph agent + HITL approval + deterministic safety rules
- Sprint 7: LoRA/QLoRA fine-tuning experiment
- Sprint 8: Observability (Langfuse + Prometheus/Grafana)
- Sprint 9 (remaining): Explainability, AI Investigator, Recommendation, Observability screens
- Sprint 10: CI/CD + selective cloud deployment
