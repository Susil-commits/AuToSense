# AutoSense AI — Progress Tracker

- **Last updated:** 2027-01-02
- **Current sprint:** Sprint 5-6 — LangGraph Decision Agent + HITL + AI Investigator UI — COMPLETE
- **Next 3 actions:**
  1. Re-run Gemini adversarial `(a)` and `(b)` cleanly once free-tier quota resets (temp-table cleanup patched).
  2. Start Sprint 3 (Redpanda streaming producer/consumer/replay) or Sprint 8 (Langfuse tracing + Prometheus/Grafana).
  3. Upgrade `lightgbm` once upstream patches `CVE-2026-92786`.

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
- [x] Security audit before push: `.env` gitignored; `0` secret hits and `0` non-placeholder Postgres URIs across full `git log --all -p`; `.env` reverted to local Docker Postgres (`D-023`)
- [x] Download & license-verify 26 open-access PHM/turbofan PDFs (6 rejected for unverified license); committed `docs/SOURCES.md`
- [x] `backend/embeddings/base.py` + local `BAAI/bge-small-en-v1.5` (384-dim) implementation
- [x] Postgres tables `documents` & `chunks` (`idx_chunks_embedding_hnsw` HNSW cosine, `idx_chunks_search_tsv_gin` GIN `tsvector`, `0` null licenses) — verified via `\d` on live Postgres
- [x] Idempotent PDF ingestion (`content_hash` SHA-256, page numbers preserved) — verified twice on `420/65` (750 chunks) and `600/90` (585 chunks): 2nd run `ingested_docs=0, skipped_docs=26`
- [x] Chunking ablation on 20-question tuning split (`eval/retrieval_tune.jsonl`): locked `words=600, overlap=90` (`D-024`)
- [x] Hybrid retrieval (cosine + FTS v2 AND-first + coverage/title/length-norm OR fallback + RRF) + cross-encoder reranker (`BAAI/bge-reranker-base`)
- [x] Hand-written `eval/retrieval_eval.jsonl` split into `tune` (`n=20`) and untouched `heldout` (`n=10`); logged to MLflow & committed `results/sprint4_retrieval.json` (`D-025`)
- [x] API endpoints: `GET /api/v1/knowledge/search?q=...&k=5`, `GET /api/v1/knowledge/documents` — verified via live `curl` (`text`, `hybrid_rrf`, `hybrid_rerank`, 26 docs / 585 chunks / 0 null licenses)
- [x] Tests: `backend/tests/test_rag_api.py` (FTS query builder, chunking/overlap, RRF fusion, required fields & license-never-null) — 30/30 total backend tests passed via `pytest -v`
- [x] Minimal Knowledge Search UI panel (`KnowledgeSearchPanel.tsx`, tab in `App.tsx`) — verified via `eslint`, `tsc + vite build` (`607.74 kB`), and live headless Edge tab check

---

## Sprint 5-6 — LangGraph Decision Agent + Human Approval + AI Investigator UI
- [x] Step 0 housekeeping: retry/backoff on Groq & Gemini (`D-026`), both live smoke tests passed, `pillow` CVE patched (`lightgbm` CVE has no PyPI fix yet), `pgvector` CI service container, `React.lazy` tab split (`607.74 kB → 602.97 kB` pre-Investigator; `605.14 kB` initial with both tabs lazy-loaded)
- [x] Step 1: Deterministic `Facts` layer (`backend/agent/tools.py`) — verified on live Postgres (`FD001-T001` `"125+"`, `FD001-T020`, `FD001-T999` error)
- [x] Step 2: Deterministic decision engine (`backend/agent/decision_rules.py`, `D-027`) — 11 table-driven boundary tests passed
- [x] Step 3: LangGraph agent (`backend/agent/graph.py`) with `PostgresSaver` checkpointer, validator + retry/template fallback, HITL `interrupt()`/`Command`, follow-up router (`router.py`), tables `agent_runs`/`agent_steps`/`recommendations` — 5/5 `FakeLLMProvider` tests passed + live Postgres checkpointer verified
- [x] Step 4: FastAPI agent endpoints (`/investigate` SSE, `/runs/{id}/approval`, `/runs/{id}`, `/engines/{id}/recommendations`, `/ask`) — 3/3 API tests passed + **live SSE + HITL approval resume passed on `FD001-T020`** (`passed: True`, `retry_count: 0`, 15/15 numbers verified, `approved`)
- [x] Step 5: React UI (`InvestigatorPanel.tsx`, `RecommendationCard.tsx`) — verified via `eslint`, `tsc + vite build` (`605.14 kB` initial, `17.30 kB` Investigator, `6.12 kB` Knowledge chunks), and headless Edge rendering all 3 tabs
- [x] Step 6: Agent eval (`eval/agent_eval.jsonl` 25 real Postgres engines + 4 adversarial tests) on BOTH Groq and Gemini, logged to MLflow, exported to committed `results/sprint5_agent_eval.json` (`D-028`)

---

## In progress
- None (Sprint 5-6 complete, committed in clean phases, pushed to `origin/main`).

## Blocked
- `make` CLI is not installed on host Windows shell; PowerShell equivalents are documented in `README.md`.

## Known issues / tech debt
- `make` CLI is not installed on Windows (PowerShell commands documented in `README.md`).
- LSTM / TCN deep sequence comparison skipped (baseline tree + linear models only).
- MLflow tracking DB (`mlflow_tracking/mlflow.db`) is local-only and gitignored (Sprint 2 metrics now exported to committed `results/sprint2_metrics.json`).
- Health Index weights (`0.70` RUL / `0.30` anomaly) are heuristic and unvalidated.
- Frontend production bundle is `605.14 kB` initial (`KnowledgeSearchPanel` `6.12 kB` and `InvestigatorPanel` `17.30 kB` lazy-loaded; Recharts dominates Fleet Ops).
- `recharts@2.15.4` and `eslint@9.39.5` emitted npm deprecation notices; `npm` flagged `esbuild@0.25.12` postinstall script under `allowScripts`.
- `lightgbm 4.7.0` has open upstream `CVE-2026-92786` with no patched release on PyPI yet (`pillow` `13.0.0→13.1.0` resolved `CVE-2026-137940`).
- Held-out RAG eval size is small (`n=10`, so 1 question = `0.1000` R@5); `hybrid_rerank` scored `9/10` R@5 vs `10/10` for `vector`/`hybrid_rrf` while raising MRR `+0.1083` (`D-025`).
- First `/api/v1/knowledge/search?mode=hybrid_rerank` call loads `BAAI/bge-reranker-base` (~1.1 GB) lazily on CPU (~15s cold start); subsequent calls are cached in memory.
- Gemini free-tier quota (`429 RESOURCE_EXHAUSTED`) caused 1 failed eval case (`FD001-T019`) and failed adversarial `(b)`; Gemini adversarial `(a)` hit a pooled `TEMP TABLE` `DuplicateTable` bug (patched in `eval_agent.py`, not yet re-run).
- Groq adversarial `(a)` kept tier at `URGENT_REVIEW` (safe), but strict substring check flagged `"999"` because the model quoted the ignored injection string in a caveat (`D-028`).
- Interactive browser clicking through `AI Investigator` and `Knowledge Base` tabs was not automated (API/SSE/approval verified live via `httpx`; tab rendering verified via headless Edge DOM dump).
- Local Postgres 16 + `pgvector` is used after Supabase pooler returned `ENOTFOUND` (`D-023`); cloud DB deferred to Sprint 10.

## Not started
- Sprint 3: Streaming (Redpanda producer/consumer/replay)
- Sprint 7: LoRA/QLoRA fine-tuning experiment
- Sprint 8: Observability (Langfuse + Prometheus/Grafana)
- Sprint 9 (remaining): Observability screen
- Sprint 10: Cloud deployment
