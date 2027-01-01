# AutoSense AI — Progress Tracker

- **Last updated:** 2027-01-01
- **Current sprint:** Sprint 4 — RAG Knowledge Base (`pgvector` hybrid retrieval + reranking)
- **Next 3 actions:**
  1. Download & license-audit 25–30 open-access PHM/turbofan PDFs into `data/knowledge/raw/` and commit `docs/SOURCES.md`.
  2. Build PDF ingestion + chunking + `BAAI/bge-small-en-v1.5` embeddings into Postgres `documents`/`chunks` (HNSW + GIN).
  3. Hand-write 25–30 retrieval eval questions, benchmark all 4 retrieval configs (vector / FTS / hybrid RRF / hybrid + rerank), add API + minimal UI.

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

- [x] Add ML dependencies (`scikit-learn`, `xgboost`, `lightgbm`, `shap`, `mlflow`, `joblib`, `pandas`, `numpy`) via `uv add --directory backend`
- [x] Baseline RUL models on FD001 (`LinearRegression`, `RandomForest`, `XGBoost`, `LightGBM`) trained on 80 fit / tuned on 20 val (`D-008`) — 8 MLflow runs completed
- [x] `s6` ablation (kept vs dropped) logged and decided from val data (`D-019`, superseding `D-012`) — no measurable difference (val RMSE deltas of `0.01–0.08` on 20 engines, within noise); kept `s6` by default
- [x] Refit best model (`lightgbm__keep_s6`) on all 100 train engines and evaluate on official FD001 test set (`D-013`) — clipped-125 RMSE `16.2155` / MAE `11.9438` / NASA `563.45` (`4ee57db2283f43239d41262c21d2c87c`)
- [x] All runs logged to MLflow (`mlflow_tracking/mlflow.db`) with params, metrics, feature list, model artifact, and git commit hash (`f7b7d14`)
- [x] Anomaly detection (`IsolationForest` on early-life `cycle <= 30` only, ROC-AUC `0.9922`) vs `OneClassSVM` (`0.9979`) logged to MLflow (`D-014`)
- [x] Composite deterministic Health Index (0–100) documented in `DECISIONS.md` (`D-015`) and implemented in `backend/ml/health_index.py`
- [x] SHAP `TreeExplainer` top-10 attributions per engine stored in Postgres (`engine_explanations`) + sanity check (0 dropped sensors leaked; top-1: `s3_roll_mean` on 67/100 engines; mean `s6` share `1.228%`)
- [x] Postgres tables `predictions` & `engine_explanations` + idempotent versioned scoring script (`ml.score_fleet`) — **verified on live Postgres**: ran twice, `predictions=100`, `engine_explanations=100` (`healthy=61`, `warning=12`, `critical=27`, `capped 125+=3`, train `unscored=100`)
- [x] New API endpoints: `/api/v1/engines/{id}/prediction`, `/api/v1/engines/{id}/explanation`, `/api/v1/fleet/summary` — **verified on SQLite** (`pytest`) **and live Postgres** (`curl`: `summary?split=test` → `healthy=61, warning=12, critical=27, capped_rul_count=3`; `FD001-T001` → `rul_display="125+"`; `FD001-T020` → `rul_display="10.3"`, `health_index=10.06`, SHAP caption verified)
- [x] Updated React UI: real status tiles/badges, RUL (`125+` cap indicator) & health columns, RUL card, anomaly badge, radial health gauge, SHAP horizontal bar chart + caption — verified via `eslint src/`, `tsc -b && vite build`, **and live headless Edge DOM** (61/12/27, `3 at 125+ cap`, `FD001-T020`, `HEALTH INDEX`, `SHAP RUL Contributions`, `recharts-bar-rectangle`, `s3_roll_mean and s11`)
- [x] Tests: metric sanity, scoring idempotency, one API test per new endpoint (`backend/tests/test_ml_and_sprint2_api.py`) — 18/18 total backend tests passed via `pytest -v`
- [x] Update `README.md` metrics table with real MLflow run IDs

---

## Sprint 2 Cleanup (Step 0 of Sprint 4)
- [x] Export all Sprint 2 metrics + MLflow run IDs to committed `results/sprint2_metrics.json` via `python -m ml.sprint2_cleanup`
- [x] Held-out Spearman correlation (anomaly score vs raw true RUL on 100 unseen test engines): `isolation_forest` `ρ=-0.7911`, `one_class_svm` `ρ=-0.7933`; superseded `D-014` with `D-020`
- [x] 5-fold `GroupKFold` (`engine_id`) robustness check for LightGBM vs XGBoost × `s6` keep/drop (`D-021`): all within 1 std (`±0.72–0.86` cycles)
- [x] `README.md` updated: headline test metrics = RAW RUL (`17.4972 / 13.0138 / 612.10`), clipped-125 secondary, Health Index labeled "heuristic, not validated", no local-only MLflow run IDs
- [x] Fleet table already defaults to `TEST (SCORED)` (`useState("test")`), unscored train behind filter

## Sprint 4 — RAG Knowledge Base (`pgvector` hybrid retrieval + reranking)
- [ ] Download & license-verify 25–40 open-access PHM/turbofan PDFs; commit `docs/SOURCES.md`
- [ ] `embeddings/base.py` + local `BAAI/bge-small-en-v1.5` (384-dim) implementation
- [ ] Postgres tables `documents` & `chunks` (HNSW on `embedding`, GIN on `tsvector`)
- [ ] Idempotent PDF ingestion (content hash, page numbers, chunking ablation across >= 2 settings)
- [ ] Hybrid retrieval (cosine + Postgres FTS + RRF) + cross-encoder reranker (`BAAI/bge-reranker-base`)
- [ ] Hand-written `eval/retrieval_eval.jsonl` (25–40 grounded Q→doc+page pairs)
- [ ] Eval 4 configs (vector / text / hybrid RRF / hybrid + rerank), log to MLflow, commit `results/sprint4_retrieval.json`
- [ ] API endpoints: `GET /api/v1/knowledge/search?q=...&k=5`, `GET /api/v1/knowledge/documents`
- [ ] Tests: ingestion idempotency, retrieval returns k results with required fields, license never null
- [ ] Minimal Knowledge Search UI panel in dashboard

---

## In progress
- Sprint 4 Step 1: downloading & license-auditing open-access PHM/turbofan papers.

## Blocked
- `make` CLI is not installed on host Windows shell; PowerShell equivalents are documented in `README.md`.

## Known issues / tech debt
- `make` CLI is not installed on Windows (PowerShell commands documented in `README.md`).
- LSTM / TCN deep sequence comparison skipped (baseline tree + linear models only).
- MLflow tracking DB (`mlflow_tracking/mlflow.db`) is local-only and gitignored (Sprint 2 metrics now exported to committed `results/sprint2_metrics.json`).
- Health Index weights (`0.70` RUL / `0.30` anomaly) are heuristic and unvalidated.
- Frontend production bundle is `600.58 kB` (Recharts; code-splitting deferred).
- `recharts@2.15.4` and `eslint@9.39.5` emitted npm deprecation notices; `npm` flagged `esbuild@0.25.12` postinstall script under `allowScripts`.
- Local `.env` currently points `POSTGRES_HOST` at an unreachable Supabase pooler tenant (`ENOTFOUND`); Sprint 4 local verification runs against Docker `pgvector/pgvector:pg16` via env override without overwriting `.env`.
- LLM provider API keys and Supabase password were pasted in chat earlier — user should rotate all three.

## Not started
- Sprint 3: Streaming (Redpanda producer/consumer/replay)
- Sprint 4: RAG knowledge base (`pgvector` hybrid retrieval + reranker)
- Sprint 5-6: LangGraph agent + HITL approval + deterministic safety rules
- Sprint 7: LoRA/QLoRA fine-tuning experiment
- Sprint 8: Observability (Langfuse + Prometheus/Grafana)
- Sprint 9 (remaining): AI Investigator, Recommendation, Observability screens
- Sprint 10: Cloud deployment
