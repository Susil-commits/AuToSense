# AutoSense AI — Progress Tracker

- **Last updated:** 2027-01-01
- **Current sprint:** Slice 1 (Scaffold → FD001 ETL → FastAPI v1 → React Fleet Dashboard)
- **Next 3 actions:**
  1. Start Docker Desktop on host and run `docker compose up -d postgres`.
  2. Run `uv run --directory backend python -m etl.load_db` and verify 200 engines + 33,727 readings in Postgres.
  3. Start FastAPI (`:8000`) and Vite (`:5173`) and confirm real FD001 engines render in the browser.

---

## Slice 1 — Foundation & Vertical Slice (FD001)

### Repo Scaffold & Tracking
- [x] Inspect host tools (git, uv, Python 3.12.13, node v24, npm 11, Docker Compose v5.7; `make` absent) — verified via terminal check
- [x] Scaffold repo (`backend/`, `frontend/`, `data/`, `notebooks/`, `docker-compose.yml`, `Makefile`, `.env.example`, `.gitignore`, `README.md`, `backend/llm/`) — `afa9f27`, verified with `uv sync --directory backend --python 3.12` and `ruff check .` (passed)
- [x] Initialize `docs/DECISIONS.md` and `docs/PROGRESS.md` in git — `afa9f27`

### Sprint 1 — FD001 Data Engineering (Polars + Pandera + Postgres)
- [x] Download script for NASA C-MAPSS FD001 (`backend/etl/download_cmapss.py`) — `89e037f`, ran and downloaded `train_FD001.txt` (20,631 lines), `test_FD001.txt` (13,096 lines), `RUL_FD001.txt` (100 lines)
- [x] Polars ETL: Raw → Bronze → Silver → Gold Parquet (`backend/etl/pipeline.py`) — `89e037f`, ran and wrote 6 Parquet files (gitignored)
- [x] Pandera schema validation at Bronze, Silver, and Gold layers (`backend/etl/schemas.py`) — `89e037f`, verified in live FD001 run + unit tests
- [x] Drop constant/near-constant sensors and document real variance audit (`D-006`, `data/metadata/fd001_metadata.json`) — `89e037f`, dropped `op3`, `s1`, `s5`, `s10`, `s16`, `s18`, `s19`; kept 15 sensors including `s6`
- [x] Rolling-window features (window=30) + clipped RUL labels (cap=125) in Gold — `89e037f`, verified by `test_gold_clips_rul_and_computes_rolling_features` and live FD001 run
- [x] Commit splits/metadata only (`data/metadata/`), keep raw CSVs and Parquet gitignored — `89e037f`, verified via `git status`
- [x] Pandera validation tests (`backend/tests/test_etl_schemas.py`) — `89e037f`, 8/8 passed via `pytest`
- [ ] Load engines & sensor readings into PostgreSQL 16 + pgvector (`backend/etl/load_db.py` written in `2e92958`; NOT yet run because Docker daemon is stopped)

### Sprint 9 (Slice 1 subset) — FastAPI v1
- [x] SQLAlchemy models + `backend/db/init.sql` (Postgres 16 + pgvector) — `2e92958`, `ruff check .` passed; ORM exercised via SQLite test fixture (Postgres DDL not yet executed against live Postgres)
- [x] `GET /api/v1/engines` — `2e92958`, verified via `test_list_engines_endpoint` (passed)
- [x] `GET /api/v1/engines/{id}` — `2e92958`, verified via `test_get_engine_detail_endpoint` (passed, including 404)
- [x] `GET /api/v1/engines/{id}/telemetry` — `2e92958`, verified via `test_get_engine_telemetry_endpoint` (passed, including sensor filter, 422, and 404)
- [x] API tests (`backend/tests/test_api_engines.py`) — `2e92958`, 4/4 passed via `pytest -v` (12/12 total backend tests passed)

### Sprint 9 (Slice 1 subset) — React Fleet Dashboard
- [x] Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts setup (`frontend/`) — verified via `npm --prefix frontend install` (0 vulnerabilities)
- [x] Dark ops-center Fleet Dashboard consuming real FastAPI endpoints (no hardcoded JSON) — verified via `tsc -b && vite build`
- [x] Engine telemetry detail panel (Recharts) consuming `/api/v1/engines/{id}` & `/api/v1/engines/{id}/telemetry` — verified via `tsc -b && vite build`
- [x] Frontend lint & build pass — `npm --prefix frontend run lint` (0 errors) and `npm --prefix frontend run build` (built in 3.33s)

### End-to-End Verification
- [ ] `docker compose up -d postgres` healthy — BLOCKED: Docker Desktop daemon is not running
- [ ] `make etl` / PowerShell `etl.load_db` loads FD001 into Postgres — BLOCKED: depends on live Postgres
- [ ] `make dev` / PowerShell dev servers show real FD001 engines from Postgres in browser — BLOCKED: depends on live Postgres + visual browser check

---

## In progress
- None (Slice 1 code complete; awaiting Docker Desktop startup for live Postgres + browser verification).

## Blocked
- Docker daemon (`dockerDesktopLinuxEngine`) is not running on host; `docker compose up -d postgres`, `etl.load_db`, and live end-to-end API/browser verification could not be executed.
- `make` CLI is not installed on host Windows shell; PowerShell equivalents are documented in `README.md`.

## Known issues / tech debt
- Slice 1 engines have no ML predictions yet; `status` is honestly reported as `unscored` (`D-009`) until Sprint 2 trains RUL/anomaly models.
- `s6` is near-constant (`n_unique=2`, `std=0.001389`); Sprint 2 should ablate keeping vs. dropping `s6`.
- `recharts@2.15.4` and `eslint@9.39.5` emitted npm deprecation notices; Vite bundle chunk is 594 kB (Recharts). Code-splitting and Recharts v3 upgrade are deferred.
- `npm` flagged `esbuild@0.25.12` postinstall script under `allowScripts` notice (build still succeeded).
- `shadcn_ui - The Foundation for your Design System.html` (86 MB) sits in repo root and is gitignored (left untouched locally).

## Not started
- Sprint 2: ML models (XGBoost/LightGBM RUL, Isolation Forest anomaly, SHAP, MLflow)
- Sprint 3: Streaming (Redpanda producer/consumer/replay)
- Sprint 4: RAG knowledge base (`pgvector` hybrid retrieval + reranker)
- Sprint 5-6: LangGraph agent + HITL approval + deterministic safety rules
- Sprint 7: LoRA/QLoRA fine-tuning experiment
- Sprint 8: Observability (Langfuse + Prometheus/Grafana)
- Sprint 9 (remaining): Explainability, AI Investigator, Recommendation, Observability screens
- Sprint 10: CI/CD + selective cloud deployment
