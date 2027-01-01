# AutoSense AI — Progress Tracker

- **Last updated:** 2027-01-01
- **Current sprint:** Sprint 2 — RUL + Anomaly + Health Index + SHAP + MLflow (Step 0 complete)
- **Next 3 actions:**
  1. Add ML deps (`scikit-learn`, `xgboost`, `lightgbm`, `shap`, `mlflow`, `joblib`) and train FD001 RUL baseline models + `s6` ablation logged to MLflow.
  2. Train Isolation Forest anomaly detector (early-life healthy cycles), compute composite 0-100 health index, and run TreeExplainer SHAP.
  3. Add Postgres `predictions` + `engine_explanations` tables, idempotent scorer, new API endpoints, updated Fleet Dashboard + Engine Detail UI, and tests.

---

## Slice 1 — Foundation & Vertical Slice (FD001) — COMPLETE

### Repo Scaffold & Tracking
- [x] Inspect host tools (git, uv, Python 3.12.13, node v24, npm 11, Docker Compose v5.7; `make` absent) — verified via terminal check
- [x] Scaffold repo (`backend/`, `frontend/`, `data/`, `notebooks/`, `docker-compose.yml`, `Makefile`, `.env.example`, `.gitignore`, `README.md`, `backend/llm/`) — `afa9f27`, verified with `uv sync --directory backend --python 3.12` and `ruff check .` (passed)
- [x] Initialize `docs/DECISIONS.md` and `docs/PROGRESS.md` in git — `afa9f27`
- [x] Housekeeping: restore newline-only diffs, move 86 MB HTML snapshot outside repo root, add `.github/workflows/ci.yml` (`D-011`) — verified via `git status`

### Sprint 1 — FD001 Data Engineering (Polars + Pandera + Postgres)
- [x] Download script for NASA C-MAPSS FD001 (`backend/etl/download_cmapss.py`) — `89e037f`, ran (`train=20,631`, `test=13,096`, `RUL=100` lines)
- [x] Polars ETL: Raw → Bronze → Silver → Gold Parquet (`backend/etl/pipeline.py`) — `89e037f`, ran (6 Parquet files, gitignored)
- [x] Pandera schema validation at Bronze, Silver, and Gold layers (`backend/etl/schemas.py`) — `89e037f`, verified in live FD001 run + unit tests
- [x] Drop constant/near-constant sensors and document real variance audit (`D-006`, `data/metadata/fd001_metadata.json`) — `89e037f`, dropped `op3`, `s1`, `s5`, `s10`, `s16`, `s18`, `s19`; kept 15 sensors including `s6`
- [x] Rolling-window features (window=30) + clipped RUL labels (cap=125) in Gold — `89e037f`, verified by `test_gold_clips_rul_and_computes_rolling_features` and live FD001 run
- [x] Commit splits/metadata only (`data/metadata/`), keep raw CSVs and Parquet gitignored — `89e037f`, verified via `git status`
- [x] Pandera validation tests (`backend/tests/test_etl_schemas.py`) — `89e037f`, 8/8 passed via `pytest`
- [x] Load engines & sensor readings into PostgreSQL 16 + pgvector (`backend/etl/load_db.py`) — **verified on live Postgres**: ran twice, `engines=200`, `sensor_readings=33727` both runs (idempotent, zero errors)

### Sprint 9 (Slice 1 subset) — FastAPI v1
- [x] SQLAlchemy models + `backend/db/init.sql` (Postgres 16 + pgvector) — **verified on SQLite** (`pytest`) **and live Postgres** (`\dx` shows `vector 1.0.0`, `\d engines` shows `engines_status_check`, `\d sensor_readings` shows `uq_sensor_readings_engine_cycle` and `idx_sensor_readings_engine_cycle_desc`)
- [x] `GET /api/v1/engines` — **verified on SQLite** (`test_list_engines_endpoint`) **and live Postgres** (`curl`: `total=200`, `unscored=200`)
- [x] `GET /api/v1/engines/{id}` — **verified on SQLite** (`test_get_engine_detail_endpoint`) **and live Postgres** (`curl` `FD001-U001`: `last_cycle=192`, 15 active sensors)
- [x] `GET /api/v1/engines/{id}/telemetry` — **verified on SQLite** (`test_get_engine_telemetry_endpoint`) **and live Postgres** (`curl` `FD001-U001?sensors=s2,s4&limit=3`: ordered readings returned)
- [x] API tests (`backend/tests/test_api_engines.py`) — **verified on SQLite** fixture (4/4 passed)

### Sprint 9 (Slice 1 subset) — React Fleet Dashboard
- [x] Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts setup (`frontend/`) — verified via `npm --prefix frontend install` (0 vulnerabilities)
- [x] Dark ops-center Fleet Dashboard consuming real FastAPI endpoints (no hardcoded JSON) — verified via `tsc -b && vite build` **and live headless Edge DOM** (`200 of 200 engines`, `Unscored: 200`)
- [x] Engine telemetry detail panel (Recharts) consuming `/api/v1/engines/{id}` & `/api/v1/engines/{id}/telemetry` — **verified via live headless Edge DOM** (SVG line chart plotted `FD001-T001` `s2` cycles 1..31)
- [x] Frontend lint & build pass — `npm --prefix frontend run lint` (0 errors) and `npm --prefix frontend run build` (built in 3.33s)

### End-to-End Verification (Slice 1)
- [x] `docker compose up -d postgres --wait` healthy — **verified on live Postgres** (`pgvector/pgvector:pg16`, container `autosense-postgres` Healthy)
- [x] `etl.load_db` loads FD001 into Postgres idempotently — **verified on live Postgres** (2 runs → 200 engines, 33,727 readings)
- [x] `uvicorn :8000` + `vite :5173` show real FD001 engines from Postgres in browser — **verified via `curl`, CORS headers, and headless Edge DOM dump**

---

## Sprint 2 — RUL + Anomaly + Health Index + SHAP + MLflow

- [ ] Add ML dependencies (`scikit-learn`, `xgboost`, `lightgbm`, `shap`, `mlflow`, `joblib`)
- [ ] Baseline RUL models on FD001 (`LinearRegression`, `RandomForest`, `XGBoost`, `LightGBM`) trained on 80 fit / tuned on 20 val (`D-008`)
- [ ] `s6` ablation (kept vs dropped) logged and decided from val data
- [ ] Refit best model on all 100 train engines and evaluate on official FD001 test set (RMSE, MAE, NASA asymmetric score)
- [ ] All runs logged to MLflow (params, metrics, feature list, model artifact, git commit hash)
- [ ] Anomaly detection (Isolation Forest on early-life healthy cycles only) + comparison (`OneClassSVM`)
- [ ] Composite deterministic Health Index (0–100) documented in `DECISIONS.md`
- [ ] SHAP `TreeExplainer` top-k attributions per engine stored in Postgres (`engine_explanations`) + sanity check
- [ ] Postgres tables `predictions` & `engine_explanations` + idempotent versioned scoring script updating `engines.status`
- [ ] New API endpoints: `/api/v1/engines/{id}/prediction`, `/api/v1/engines/{id}/explanation`, `/api/v1/fleet/summary`
- [ ] Updated React UI: real status tiles/badges, RUL (`125+` cap indicator) & health columns, RUL card, anomaly badge, radial health gauge, SHAP horizontal bar chart + caption
- [ ] Tests: metric sanity, scoring idempotency, one API test per new endpoint
- [ ] Update `README.md` metrics table with real MLflow run IDs

---

## In progress
- Starting Sprint 2 ML dependencies & training pipeline.

## Blocked
- `make` CLI is not installed on host Windows shell; PowerShell equivalents are documented in `README.md`.

## Known issues / tech debt
- `recharts@2.15.4` and `eslint@9.39.5` emitted npm deprecation notices; Vite bundle chunk is 594 kB (Recharts). Code-splitting and Recharts v3 upgrade are deferred.
- `npm` flagged `esbuild@0.25.12` postinstall script under `allowScripts` notice (build still succeeded).

## Not started
- Sprint 3: Streaming (Redpanda producer/consumer/replay)
- Sprint 4: RAG knowledge base (`pgvector` hybrid retrieval + reranker)
- Sprint 5-6: LangGraph agent + HITL approval + deterministic safety rules
- Sprint 7: LoRA/QLoRA fine-tuning experiment
- Sprint 8: Observability (Langfuse + Prometheus/Grafana)
- Sprint 9 (remaining): AI Investigator, Recommendation, Observability screens
- Sprint 10: Cloud deployment
