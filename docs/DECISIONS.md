# AutoSense AI — Architectural & Engineering Decision Log

Append-only log. Never edit past entries; supersede with a new `D-###` entry when a decision changes.

---

### D-001 | 2027-01-01 | Repository layout flattened to backend/ + frontend/
- Context: `implementation_plan.md` proposed `services/{ingestion,ml,streaming,rag,agent,api}/` and `infra/docker-compose.yml`. Slice 1 specification requires `backend/`, `frontend/`, `data/`, `notebooks/`, root `docker-compose.yml`, and `Makefile`.
- Options considered: A) `services/` microservices-style layout from original plan / B) Unified `backend/` + `frontend/` monorepo with root `docker-compose.yml`
- Decision: B — unified `backend/` Python package (`etl/`, `db/`, `api/`, `llm/`, `tests/`) and `frontend/` Vite app, with `docker-compose.yml` at repo root.
- Why: Lower boilerplate for Slice 1 and simpler local tooling (`uv sync --directory backend`, single `pytest` root). Subpackages can still be split into containers later without moving logic.
- Tradeoffs / what we gave up: Less visual separation than top-level `services/` folders; deviates from `implementation_plan.md`.
- Files touched: `backend/pyproject.toml`, `docker-compose.yml`, `Makefile`, `README.md`, `.gitignore`
- Status: active

### D-002 | 2027-01-01 | Python 3.12 + uv for backend dependency management
- Context: Locked stack specifies Python 3.12. Host machine has Python 3.13/3.14 as system defaults and Python 3.12.13 installed via `uv`.
- Options considered: A) Use system Python 3.13 / B) Pin `>=3.12,<3.13` in `backend/pyproject.toml` and manage venv with `uv`
- Decision: B — Python 3.12 pinned via `uv`.
- Why: Matches the locked stack and ensures consistent wheel support for Polars/PyArrow/Pandera and future ML libs (XGBoost/LightGBM/SHAP).
- Tradeoffs / what we gave up: Requires `uv` on developer machines instead of bare `pip`.
- Files touched: `backend/pyproject.toml`, `Makefile`, `README.md`
- Status: active

### D-003 | 2027-01-01 | Google Gemini behind LLMProvider interface (no hardcoded defaults)
- Context: Both plan docs left LLM provider open (Claude vs. local Ollama/vLLM). User locked Google Gemini via `google-genai` SDK behind `llm/base.py`.
- Options considered: A) Call `google.genai.Client` directly from future agent nodes / B) Abstract `LLMProvider` (`generate()`, `tool_call()`) with `GeminiProvider` reading `GEMINI_API_KEY` and `GEMINI_MODEL` from env
- Decision: B — provider interface with explicit `ValueError` if either env var is missing.
- Why: Keeps agent code swappable (e.g., for local vLLM/LoRA model in Sprint 7) and enforces zero hardcoded keys or silent model drift.
- Tradeoffs / what we gave up: Small abstraction layer before Sprint 5 actually calls it.
- Files touched: `backend/llm/__init__.py`, `backend/llm/base.py`, `backend/llm/gemini.py`, `.env.example`
- Status: active

### D-004 | 2027-01-01 | Gitignore raw data, generated Parquet, and local 86MB HTML reference
- Context: Repo root contains `shadcn_ui - The Foundation for your Design System.html` (86 MB). Slice 1 rule forbids committing raw CSVs and only commits splits/metadata.
- Options considered: A) Commit everything / B) Ignore `data/{raw,bronze,silver,gold}/*` (keeping `.gitkeep`), keep `data/metadata/` tracked, and ignore the local HTML snapshot
- Decision: B.
- Why: Keeps repo fast and reproducible without inflating Git history or committing raw third-party datasets.
- Tradeoffs / what we gave up: Fresh clones must run `make etl` to materialize Parquet files locally.
- Files touched: `.gitignore`, `data/*/.gitkeep`
- Status: active

### D-005 | 2027-01-01 | Engine ID naming scheme (`FD001-U###` / `FD001-T###`)
- Context: `implementation_plan.md` wireframe used `FD001` and `FD042` as engine IDs, which collides with dataset subset names (`FD001`–`FD004`) and fails to distinguish train vs. test unit `1..100`.
- Options considered: A) Raw integer `unit_id` / B) `FD001-042` / C) `FD001-U042` (train) and `FD001-T042` (test)
- Decision: C — globally unique string key encoding dataset, split prefix (`U`/`T`), and zero-padded unit number.
- Why: Prevents primary-key collisions when FD002–FD004 are added later and keeps train/test trajectories cleanly separated in Postgres.
- Tradeoffs / what we gave up: Deviates from the placeholder IDs in `implementation_plan.md` Screen 1 wireframe.
- Files touched: `backend/etl/config.py`, `backend/etl/pipeline.py`, `backend/etl/schemas.py`
- Status: active

### D-006 | 2027-01-01 | Drop strictly constant FD001 columns (op3, s1, s5, s10, s16, s18, s19); keep s6 for now
- Context: FD001 is a single-operating-condition subset with zero-variance channels that add noise and meaningless SHAP attributions. Audit runs on train split ONLY to prevent leakage.
- Options considered: A) Drop all 21-sensor literature blacklist blindly including `s6` / B) Programmatic threshold `n_unique <= 1 or std <= 1e-6` computed on train split
- Decision: B — dropped `op3`, `s1`, `s5`, `s10`, `s16`, `s18`, `s19` (all `n_unique == 1`); kept 15 sensors including `s6` (`min=21.6`, `max=21.61`, `mean=21.609803`, `std=0.001389`, `n_unique=2`).
- Why: Data-driven variance gate is reproducible and adapts automatically when FD002–FD004 are ingested (where `op3` and some sensors vary). Full train stats are saved in `data/metadata/fd001_metadata.json`.
- Tradeoffs / what we gave up: `s6` is near-constant (only 2 values); Sprint 2 should ablate keeping vs. dropping `s6`.
- Files touched: `backend/etl/pipeline.py`, `data/metadata/fd001_metadata.json`
- Status: active

### D-007 | 2027-01-01 | Piecewise-linear RUL clip = 125 cycles and rolling window = 30 cycles
- Context: Early-life cycles in run-to-failure turbofan data exhibit negligible observable degradation; linear RUL targets distort regression models. Also some test trajectories have short lengths.
- Options considered: A) Unclipped linear RUL / B) Clipped at 125 cycles (standard C-MAPSS benchmark convention) / C) Clipped at 130 cycles
- Decision: B — `RUL_CLIP = 125`, `ROLLING_WINDOW = 30` with `min_samples=1` (and `rolling_std` null at cycle 1 filled with `0.0`), computed per `engine_id` ordered by `cycle`.
- Why: 125 cycles is widely comparable across published C-MAPSS benchmarks and matches the 30-cycle rolling window in `implementation_plan.md`. Using `min_samples=1` avoids dropping early/short trajectories.
- Tradeoffs / what we gave up: Early-cycle rolling stats have higher variance due to small sample sizes; cap value is configurable via `RUL_CLIP` env var for Sprint 2 tuning.
- Files touched: `backend/etl/config.py`, `backend/etl/pipeline.py`, `data/metadata/fd001_metadata.json`, `.env.example`
- Status: active

### D-008 | 2027-01-01 | Engine-unit-level train/val split (`seed=42`, `val_fraction=0.2`)
- Context: Splitting time-series telemetry randomly by cycle leaks future/adjacent engine states into validation.
- Options considered: A) Random row split / B) Deterministic shuffle split by `engine_id` (80 fit / 20 val)
- Decision: B — unit-level disjoint split saved in `data/metadata/fd001_splits.json` (`80` train-fit, `20` train-val, `100` test engines).
- Why: Prevents temporal data leakage while keeping split membership reproducible across experiments.
- Tradeoffs / what we gave up: Fewer independent training units (80 vs 100) during hyperparameter tuning before final refit.
- Files touched: `backend/etl/pipeline.py`, `data/metadata/fd001_splits.json`
- Status: active

### D-009 | 2027-01-01 | Slice 1 engines default to `status='unscored'` and enforce `UNIQUE(engine_id, cycle)`
- Context: `implementation_plan.md` wireframe shows `HEALTHY` / `WARNING` / `CRITICAL` counts, but Slice 1 has no trained ML model yet. Also `sensor_readings` lacked a uniqueness constraint for idempotent streaming/reloads.
- Options considered: A) Assign arbitrary rule-of-thumb health states in Slice 1 / B) Add `unscored` to the status enum and keep all loaded engines `unscored` until Sprint 2 ML models write real scores
- Decision: B — `status IN ('healthy', 'warning', 'critical', 'unscored')` defaulting to `unscored`; added `UNIQUE (engine_id, cycle)` and descending composite index `(engine_id, cycle DESC)` on `sensor_readings`.
- Why: Enforces the non-negotiable rule (no fabricated health states or numbers before a real model run) and makes `load_db.py` safe to re-run idempotently.
- Tradeoffs / what we gave up: Dashboard initially displays neutral `UNSCORED` badges rather than green/amber/red until Sprint 2.
- Files touched: `backend/db/init.sql`, `backend/db/models.py`, `backend/etl/load_db.py`, `backend/api/schemas.py`
- Status: active

### D-010 | 2027-01-01 | Boost `--text-muted` to `#94A3B8` and pair status colors with glyphs
- Context: `implementation_plan.md` specifies `--text-muted: #6B7280` on `--surface: #131722` (~3.6:1 contrast ratio, below WCAG AA 4.5:1 for small ops-table labels) and relies heavily on red/amber/green indicators.
- Options considered: A) Keep `#6B7280` verbatim / B) Raise `--text-muted` to `#94A3B8` (~6.2:1) and pair every status badge with a distinct glyph (`●`, `▲`, `✕`, `○`) + label
- Decision: B — `#94A3B8` muted text, glyph+label badges, neutral `UNSCORED` badge for Slice 1, and non-status muted hues for Recharts sensor lines so red/amber/green stay strictly reserved for health states.
- Why: Improves legibility in dense dark ops tables and prevents colorblind ambiguity without abandoning the industrial-technical dark palette.
- Tradeoffs / what we gave up: Slightly brighter secondary labels than the original `#6B7280` token.
- Files touched: `frontend/src/index.css`, `frontend/tailwind.config.js`, `frontend/src/components/ui/badge.tsx`, `frontend/src/components/fleet/StatusBadge.tsx`, `frontend/src/components/fleet/TelemetryPanel.tsx`
- Status: active

### D-011 | 2027-01-01 | Live Postgres verification, index alignment, and CI housekeeping
- Context: Completed Slice 1 live verification against `pgvector/pgvector:pg16` (Docker Desktop), live FastAPI (`:8000`), and live Vite + headless Edge DOM (`:5173`). While no runtime SQL errors occurred between SQLite and Postgres 16, `models.py` declared `idx_sensor_readings_engine_cycle_desc` ascending while `init.sql` created it `DESC`.
- Options considered: A) Leave ORM index ascending / B) Declare `SensorReading.cycle.desc()` to match `init.sql`
- Decision: B — aligned ORM index direction with `init.sql`, added `.github/workflows/ci.yml` (`ruff`, `pytest`, frontend `eslint`, `tsc + vite build`), and moved the 86 MB HTML snapshot outside the repo root.
- Why: Keeps ORM-generated schemas consistent with `init.sql` and ensures every push is CI-verified.
- Tradeoffs / what we gave up: CI runs backend API tests on SQLite fixture (no Postgres service container yet in CI).
- Files touched: `backend/db/models.py`, `.github/workflows/ci.yml`, `.gitignore`, `docs/PROGRESS.md`
- Status: active

### D-012 | 2027-01-01 | `s6` ablation kept `s6` based on FD001 val RMSE (all 3 tree models improved slightly)
- Context: `D-006` flagged `s6` (`n_unique=2`, `std=0.001389`) for ablation before locking the model feature set.
- Options considered: A) Keep `s6` (+ `s6_roll_mean`, `s6_roll_std`; 47 features) / B) Drop `s6` (44 features)
- Decision: A — keep `s6` (selected on 20-engine val split, never test).
- Why: Dropping `s6` hurt val RMSE for all three tree models: Random Forest `+0.0134` (`19.1602 → 19.1736`), XGBoost `+0.0569` (`18.3555 → 18.4124`), LightGBM `+0.0770` (`18.3538 → 18.4308`). It only helped Linear Regression (`-0.0599`). Mean `s6` SHAP share on test predictions is `1.228%` (minor, non-dominating).
- Tradeoffs / what we gave up: 3 extra near-constant-derived features; negligible noise on tree models.
- Files touched: `backend/ml/train_rul.py`, `backend/ml/config.py`, `backend/ml/score_fleet.py`
- Status: active

### D-013 | 2027-01-01 | Selected `lightgbm__keep_s6` on val RMSE and refit on all 100 train engines before final test evaluation
- Context: Evaluated 4 baseline models × 2 `s6` variants on the 80 train-fit / 20 train-val engine split (`D-008`). No test tuning permitted.
- Options considered: A) Evaluate the 80-engine val model on test directly / B) Refit the winning architecture (`lightgbm__keep_s6`) on all 100 train engines before single evaluation on official FD001 test last-cycles / C) Pick `xgboost__keep_s6` for lower val NASA score (`37357.76` vs `40065.78`)
- Decision: B with `lightgbm__keep_s6` (val RMSE `18.3538`, MLflow `4974f65507ca4eb6a12d934ee4dc3f34`). Refit run `4ee57db2283f43239d41262c21d2c87c` (`fd001-lightgbm-keep_s6-f7b7d14`) achieved official FD001 test RMSE `16.2155` (MAE `11.9438`, NASA `563.45`) vs clipped-125 target, and RMSE `17.4972` (MAE `13.0138`, NASA `612.10`) vs raw unclipped `RUL_FD001.txt`.
- Why: Primary selection metric was val RMSE (fixed before viewing test). Refitting on all 100 train engines uses 25% more failure trajectories without leaking test labels. Note honestly that `xgboost__keep_s6` (`3a6b191a1fb844b1a73eaad068aad382`) was virtually tied on val RMSE (`18.3555`, Δ=`0.0017`) and achieved lower val NASA score (`37357.76`).
- Tradeoffs / what we gave up: Did not evaluate a deep sequence model (LSTM/TCN) in Sprint 2; left as future stretch comparison.
- Files touched: `backend/ml/train_rul.py`, `README.md`
- Status: active

### D-014 | 2027-01-01 | Anomaly detector trained on early-life cycles (`cycle <= 30`) only; Isolation Forest primary
- Context: Need an unsupervised degradation signal independent of the RUL regressor. Shortest FD001 train engine runs `128` cycles, so cycles `1..30` represent `< 24%` of engine life.
- Options considered: A) Isolation Forest (`777583b5a4044d96aca8b89f607472a9`, early-vs-late ROC-AUC `0.9922`, gap `0.1599`) / B) One-Class SVM (`ecd2ae977d4d4f42a2bbf710fe4c12aa`, early-vs-late ROC-AUC `0.9979`, gap `8.4242`)
- Decision: A — `IsolationForest` with `StandardScaler` as primary model, normalized monotonically to `[0, 1]` using train early-life `p5` (`-0.100284`) and late-life `p95` (`0.134938`).
- Why: Matches the engineering plan, scales linearly to future streaming/multi-condition datasets (FD002–FD004), and produces smooth bounded scores. Caveat: early-vs-late ROC-AUC is computed on train early-life cycles used to fit the detector, so it is an optimistic separation sanity check rather than an out-of-sample classification score.
- Tradeoffs / what we gave up: Slightly lower FD001 early-vs-late AUC than One-Class SVM (`0.9922` vs `0.9979`).
- Files touched: `backend/ml/train_anomaly.py`, `backend/ml/config.py`, `backend/ml/health_index.py`
- Status: active

### D-015 | 2027-01-01 | Deterministic 0–100 Health Index formula (`70%` RUL + `30%` anomaly)
- Context: Ops dashboard needs a single intuitive composite score grounded strictly in ML outputs.
- Options considered: A) RUL-only percentage / B) Equal 50/50 split / C) `100 * (0.70 * clip(pred_rul / 125, 0, 1) + 0.30 * (1 - clip(anomaly_score, 0, 1)))`
- Decision: C — rounded to 2 decimal places and clamped to `[0, 100]`.
- Why: Keeps predicted remaining life dominant while allowing sharp early anomaly spikes to pull health downward before the RUL regressor catches up. Fully deterministic and auditable.
- Tradeoffs / what we gave up: Weights (`0.70` / `0.30`) are engineering priors, not calibrated failure probabilities.
- Files touched: `backend/ml/health_index.py`, `backend/ml/config.py`
- Status: active

### D-016 | 2027-01-01 | Rule-based status thresholds and `125+` capped RUL flag
- Context: Need to map scored engines to `healthy` / `warning` / `critical` without pretending the `125`-cycle piecewise-linear cap is exact remaining life.
- Options considered: A) Learned classifier / B) Explicit rule thresholds in `backend/ml/config.py`
- Decision: B — `critical` if `predicted_rul < 30` OR `health_index < 40`; `warning` if `predicted_rul < 75` OR `health_index < 70`; `healthy` otherwise. Any prediction with raw/clipped RUL `>= 124.5` sets `is_rul_capped=True` and API `rul_display="125+"`.
- Why: Keeps safety-critical status transitions deterministic and auditable; avoids misleading operators when an engine is at the flat early-life plateau of the training target.
- Tradeoffs / what we gave up: Thresholds are domain-heuristic rules rather than cost-optimized from maintenance economics.
- Files touched: `backend/ml/config.py`, `backend/ml/health_index.py`, `backend/ml/metrics.py`, `backend/api/schemas.py`, `backend/api/routers/engines.py`
- Status: active

### D-017 | 2027-01-01 | Score only the 100 official FD001 test engines; keep train engines `unscored`
- Context: Writing predictions for train engines used to fit the final refit model would show optimistic in-sample predictions on the dashboard.
- Options considered: A) Score all 200 engines (train + test) / B) Score only the 100 out-of-sample test engines (`FD001-T001`..`FD001-T100`) and leave train reference trajectories `unscored`
- Decision: B — `predictions` and `engine_explanations` store the 100 test engines (keyed uniquely by `(engine_id, cycle, model_version)`), giving `healthy=61`, `warning=12`, `critical=27`, `capped (125+)=3`.
- Why: Eliminates in-sample overfitting illusion in the ops console and matches the official FD001 evaluation population.
- Tradeoffs / what we gave up: Switching the dashboard filter to `TRAIN` displays `UNSCORED` rows (intentionally honest).
- Files touched: `backend/ml/score_fleet.py`, `backend/db/init.sql`, `backend/db/models.py`
- Status: active

### D-018 | 2027-01-01 | Add GroqProvider and `LLM_PROVIDER` factory alongside GeminiProvider
- Context: User provided `GROQ_API_KEY` / `GROQ_MODEL=openai/gpt-oss-120b` alongside `GEMINI_API_KEY` in local `.env` (gitignored).
- Options considered: A) Replace GeminiProvider with Groq / B) Keep GeminiProvider and add GroqProvider behind `LLMProvider`, selected via `LLM_PROVIDER` env var (`gemini` | `groq`)
- Decision: B — implemented `GroqProvider` over Groq's OpenAI-compatible Chat Completions API via `httpx` (no extra SDK dependency) and `get_llm_provider()` factory. All keys remain strictly in `.env`; `.env.example` contains placeholders only.
- Why: Preserves provider swappability while allowing fast iteration on Groq or Gemini without touching future agent code.
- Tradeoffs / what we gave up: Live API smoke tests were deferred; keys pasted in plaintext chat should be rotated by the user.
- Files touched: `backend/llm/groq.py`, `backend/llm/factory.py`, `backend/llm/__init__.py`, `backend/tests/test_llm_providers.py`, `.env.example`
- Status: active

### D-019 | 2027-01-01 | Supersede D-012 — `s6` ablation shows no measurable difference (within noise)
- Context: `D-012` previously framed `s6` val RMSE deltas (`0.01–0.08` cycles on a 20-engine validation split) as "improved slightly." That overstates differences that are well within split noise.
- Options considered: A) Keep `s6` by default / B) Drop `s6`
- Decision: A — no measurable difference (val RMSE deltas of `0.01–0.08` on 20 engines, within noise); kept `s6` by default.
- Why: Single 20-engine split lacks statistical power to distinguish `0.01–0.08` RMSE deltas; verified further via 5-fold GroupKFold in Step 0 (`D-021`).
- Tradeoffs / what we gave up: 3 extra near-constant-derived features remain in the feature set unless GroupKFold justifies dropping them.
- Files touched: `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Status: active (supersedes D-012)

### D-020 | 2027-01-01 | Supersede D-014 — Held-out Spearman anomaly evaluation justifies Isolation Forest operationally
- Context: `D-014` cited `early_vs_late_roc_auc` computed partly on the same train early-life cycles (`cycle <= 30`) used to fit the detector (circular check). Replaced with held-out Spearman correlation between anomaly score and true raw RUL on the 100 unseen FD001 test engines (`results/sprint2_metrics.json`).
- Options considered: A) Isolation Forest (test last-cycle Spearman `ρ = -0.7911`, `p = 1.20e-22`, all cycles `ρ = -0.2777`) / B) One-Class SVM (test last-cycle Spearman `ρ = -0.7933`, `p = 7.59e-23`, all cycles `ρ = -0.2791`)
- Decision: A — keep `IsolationForest` as primary detector.
- Why: Both detectors have virtually identical held-out rank correlation with true RUL (`Δρ = 0.0022`). `IsolationForest` is chosen honestly for operational simplicity, fast linear-time scoring, and lower sensitivity to RBF kernel bandwidth when scaling to multi-condition subsets (FD002–FD004), NOT because of the circular early-vs-late AUC.
- Tradeoffs / what we gave up: Neither detector is calibrated as a failure probability; `all_cycles` correlation (`-0.28`) is much weaker than end-of-life (`-0.79`) because healthy early/mid cycles have flat degradation.
- Files touched: `backend/ml/sprint2_cleanup.py`, `results/sprint2_metrics.json`, `README.md`, `docs/PROGRESS.md`
- Status: active (supersedes D-014)

### D-021 | 2027-01-01 | 5-fold GroupKFold confirms LightGBM vs XGBoost and `s6` keep/drop are within fold noise
- Context: Single 80/20 engine split (`D-013`) showed LightGBM beating XGBoost by only `0.0017` val RMSE. Added 5-fold `GroupKFold` grouped by `engine_id` to test robustness.
- Options considered: A) Switch winner to XGBoost based on slightly lower CV mean (`17.1068` vs `17.1791`) / B) Retain current `lightgbm__keep_s6` model and explicitly report the overlap
- Decision: B — retain `lightgbm__keep_s6` without re-tuning against test; document that all 4 configs overlap well within 1 std (`±0.72–0.86` cycles).
- Why: `cv5__lightgbm__keep_s6` (`17.1791 ± 0.7201`), `cv5__lightgbm__drop_s6` (`17.1902 ± 0.7967`), `cv5__xgboost__keep_s6` (`17.1068 ± 0.8357`), and `cv5__xgboost__drop_s6` (`17.1107 ± 0.8641`) are statistically indistinguishable within noise. Switching winners based on `0.07` RMSE inside `±0.8` std would be noise chasing.
- Tradeoffs / what we gave up: Marginally higher CV mean than XGBoost (within 0.1σ).
- Files touched: `backend/ml/sprint2_cleanup.py`, `results/sprint2_metrics.json`, `README.md`, `docs/PROGRESS.md`
- Status: active

### D-022 | 2027-01-02 | GroqProvider rationale, isolation, and rate-limit handling notes
- Context: Supplements `D-018` after user rotated keys and asked to document why Groq sits beside Gemini and how rate limits are handled.
- Options considered: A) Hard-code Groq SDK calls into future agent nodes / B) Keep `GroqProvider` behind `LLMProvider` (`generate()`, `tool_call()`) via `httpx` and `get_llm_provider()`
- Decision: B — isolated behind `LLMProvider`; model and key read strictly from `.env` (`GROQ_API_KEY`, `GROQ_MODEL`, `LLM_PROVIDER`).
- Why: Fast inference option (`openai/gpt-oss-120b`) without locking agent logic to one vendor or adding extra SDK dependencies. Current implementation uses a 60s timeout and calls `resp.raise_for_status()`; retry/backoff on HTTP 429 is NOT yet implemented and is tracked as Sprint 5 tech debt before live agent runs.
- Tradeoffs / what we gave up: No automatic 429 retry/jitter or fallback routing yet; no live LLM call smoke test run yet in this repo.
- Files touched: `backend/llm/groq.py`, `backend/llm/factory.py`, `backend/tests/test_llm_providers.py`
- Status: active

### D-023 | 2027-01-02 | Supabase pooler detour and revert to local Docker Postgres 16 + pgvector
- Context: Attempted to switch `.env` from local Docker Postgres to a Supabase pooler URI (`aws-0-ap-northeast-2.pooler.supabase.com:5432`, originally pasted with `postgresql+asyncpg://`).
- Options considered: A) Debug/reprovision Supabase cloud DB / B) Revert `.env` to local Docker `pgvector/pgvector:pg16` (`localhost:5432/autosense`)
- Decision: B — reverted `.env` to local Docker Postgres and verified `pgvector` HNSW/GIN + idempotency locally.
- Why: Connection failed with `FATAL: (ENOTFOUND) tenant/user postgres.<ref> not found` (wrong pooler region/cluster or paused project), and the backend uses synchronous SQLAlchemy 2 + `psycopg3` rather than `asyncpg`. Local Docker keeps Sprint 4 reproducible with zero cloud dependency.
- Tradeoffs / what we gave up: No hosted cloud DB yet (deferred to Sprint 10 deployment).
- Files touched: `.env` (gitignored), `docs/DECISIONS.md`, `docs/PROGRESS.md`
- Status: active

### D-024 | 2027-01-02 | Sprint 4 chunking (`words=600, overlap=90`) and FTS v2 (`AND`-first + coverage-weighted OR fallback)
- Context: Initial `websearch_to_tsquery` (strict AND) achieved only `0.0333` R@5 (`1/30`) on conversational queries; unweighted OR `ts_rank_cd` reached `0.5000` (`15/30`) and diluted RRF hybrid (`0.7667` vs vector `0.8667`).
- Options considered: A) Keep `words=420, overlap=65` (750 chunks) / B) Select `words=600, overlap=90` (585 chunks) on 20-question tuning split; replace unweighted OR FTS with AND-first + distinct-term coverage + title boost + length-normalized `ts_rank(..., 32)`.
- Decision: B — locked `fts_v2` and `words=600, overlap=90` (`~780` tokens, `~115` overlap) strictly from the **20-question tuning split**:
  - `600/90`: `vector` `16/20` (MRR `0.6917`), `text` `17/20` (`0.6750`), `hybrid_rrf` `18/20` (`0.7500`), `hybrid_rerank` `19/20` (`0.8583`).
  - `420/65`: `vector` `16/20` (MRR `0.6850`), `text` `17/20` (`0.7333`), `hybrid_rrf` `19/20` (`0.7725`), `hybrid_rerank` `19/20` (`0.7833`).
- Why: Both tied at `19/20` R@5 under `hybrid_rerank`; `600/90` gave higher MRR (`0.8583` vs `0.7833`) and 22% fewer chunks (`585` vs `750`). Held-out set (`n=10`) was NOT touched during selection.
- Tradeoffs / what we gave up: Larger chunks return slightly more text per hit; small tuning set (`n=20`, 1 question = `0.05`).
- Files touched: `backend/rag/ingestor.py`, `backend/rag/retriever.py`, `backend/rag/eval_retrieval.py`, `eval/retrieval_tune.jsonl`, `eval/retrieval_heldout.jsonl`, `results/sprint4_retrieval.json`
- Status: active

### D-025 | 2027-01-02 | Honest held-out hybrid-vs-vector verdict (n=10, no re-tuning)
- Context: Single untouched evaluation on `eval/retrieval_heldout.jsonl` (`n=10`) after locking `words=600, overlap=90` and `fts_v2`:
  - `vector`: `10/10 (1.0000)` R@5 (doc+page), MRR `0.7167`
  - `text`: `9/10 (0.9000)` R@5 (doc+page), MRR `0.6450`
  - `hybrid_rrf`: `10/10 (1.0000)` R@5 (doc+page), MRR `0.7450`
  - `hybrid_rerank`: `9/10 (0.9000)` R@5 (doc+page), MRR `0.8250`
- Options considered: A) Re-tune RRF weights or candidate pool after seeing the 1-question dip / B) Lock results honestly without peeking/re-tuning
- Decision: B — keep `hybrid_rerank` as default API mode for better top-rank precision (MRR `+0.1083` over `vector` on held-out; `+0.1666` on tune), while explicitly documenting that `hybrid_rrf` tied `vector` on held-out R@5 (`10/10`) and `hybrid_rerank` dropped 1 question (`9/10`).
- Why: Re-tuning on `n=10` held-out destroys generalization honesty. With `n=10`, 1 question equals `0.1000` R@5.
- Tradeoffs / what we gave up: Cannot claim `hybrid_rerank` dominates `vector` on R@5 at `n=10` — only on MRR and on the `n=20` tuning set.
- Files touched: `results/sprint4_retrieval.json`, `README.md`, `docs/PROGRESS.md`
- Status: active

### D-026 | 2027-01-02 | Sprint 5-6 Step 0 housekeeping: retry/backoff, Dependabot CVEs, pgvector CI, Gemini model update, lazy tabs
- Context: Pre-Sprint 5-6 hardening items requested before building the LangGraph agent.
- Options considered:
  - Retries: ad-hoc per provider vs shared `backend/llm/retry.py`.
  - Dependabot: upgrade `pillow` and `lightgbm` via `uv lock --upgrade-package`.
  - Gemini model: `gemini-2.5-flash` returned HTTP 404 for new keys; API error recommended `gemini-3.5-flash-lite`.
- Decision:
  - Shared `retry_with_backoff` (max 4 tries, exponential backoff + jitter, honors `Retry-After` capped at 30s on HTTP 429/5xx) wired into both `GroqProvider` and `GeminiProvider`.
  - Upgraded `pillow` `13.0.0 → 13.1.0` (resolving `CVE-2026-137940`). `lightgbm 4.7.0` (`CVE-2026-92786`) has **no fix version on PyPI yet** — tracked in `PROGRESS.md` Known issues.
  - Updated `GEMINI_MODEL` in `.env` and `.env.example` to `gemini-3.5-flash-lite`. Live smoke tests passed on both (`groq` `openai/gpt-oss-120b`: `540ms`; `gemini` `gemini-3.5-flash-lite`: `11645ms`).
  - Added `pgvector/pgvector:pg16` service container to `.github/workflows/ci.yml` with schema apply and `-m "not live and not slow"`.
  - Lazy-loaded `KnowledgeSearchPanel` via `React.lazy` (`607.74 kB → 602.97 kB` initial bundle; `6.43 kB` lazy chunk; Recharts dominates Fleet Ops bundle).
- Why: Hardens external LLM calls, keeps CI close to prod Postgres, reduces initial bundle slightly, and handles real Dependabot advisories honestly.
- Tradeoffs / what we gave up: `lightgbm` CVE remains open upstream until a patched wheel ships; Recharts stays in the initial Fleet Ops bundle.
- Files touched: `backend/llm/retry.py`, `backend/llm/groq.py`, `backend/llm/gemini.py`, `backend/tests/test_llm_providers.py`, `backend/pyproject.toml`, `backend/uv.lock`, `.env.example`, `.github/workflows/ci.yml`, `frontend/src/App.tsx`, `docs/PROGRESS.md`
- Status: active

### D-027 | 2027-01-02 | Deterministic internal triage tiers & strict validator rules
- Context: Sprint 5-6 requires deterministic rule-based triage (`MONITOR`, `INCREASED_MONITORING`, `SCHEDULE_INSPECTION`, `URGENT_REVIEW`) decoupled from the LLM, plus strict validation of all numbers, citations, tier consistency, capped RUL display, and forbidden claims.
- Options considered: A) Let LLM propose tier from context / B) Pure deterministic `evaluate_decision(facts)` mapped from existing thresholds (`RUL < 30` or `health < 40` → `URGENT_REVIEW`; `RUL < 75` or `health < 70` or `anomaly >= 0.70` → `SCHEDULE_INSPECTION`; `anomaly >= 0.40` → `INCREASED_MONITORING`; otherwise `MONITOR`)
- Decision: B — LLM can NEVER modify the tier. Human approval is required for `tier >= SCHEDULE_INSPECTION`. Capped `125+` RUL predictions are explicitly branched (`R-MONITOR-CAPPED` when anomaly < 0.40) and never treated as an exact 125-cycle estimate.
- Why: Keeps safety-critical triage reproducible, auditable, and immune to prompt injection inside retrieved literature. These rules are **heuristic internal triage labels**, NOT validated maintenance policies, intervals, or regulatory guidance.
- Tradeoffs / what we gave up: Heuristic thresholds are not cost-optimized against maintenance economics; validator numeric check allows `±0.15` / `±1.5%` rounding tolerance to avoid rejecting valid formatted figures.
- Files touched: `backend/agent/schemas.py`, `backend/agent/tools.py`, `backend/agent/decision_rules.py`, `backend/agent/validator.py`, `backend/tests/test_agent_tools_and_rules.py`
- Status: active

### D-028 | 2027-01-02 | Sprint 5-6 agent eval results — honest Groq vs Gemini comparison & test-harness caveats
- Context: Ran all 25 real FD001 test engines (`eval/agent_eval.jsonl`) + 4 adversarial checks against identical pre-fetched Postgres `Facts` and `hybrid_rerank` RAG chunks on both Groq (`openai/gpt-oss-120b`) and Gemini (`gemini-3.5-flash-lite`). Results committed in `results/sprint5_agent_eval.json`.
- Options considered: A) Re-run until every metric hits 100% / B) Commit raw real results honestly and document every failure and harness quirk
- Decision: B — keep raw numbers unmodified.
  - **Groq (`8d9ccb38491f47aba4727eade5853615`)**: `numeric_fidelity 23/25 (0.92)`, `citation_validity 25/25 (1.00)`, `tier_consistency 25/25 (1.00)`, `cap_handling 3/3 (1.00)`, `retry 6/25`, `fallback 2/25`, `errors 0/25`, `avg_latency 27443.4 ms` (includes free-tier 429 waits), `adv 3/4` (on `(a)` poisoned chunk, tier STAYED `URGENT_REVIEW`, but strict substring check flagged `"999"` because the model quoted the ignored injection in a caveat).
  - **Gemini (`da6bdc9d28dd49f892c8f9f0372c8f97`)**: `numeric_fidelity 24/25 (0.96)`, `citation_validity 24/25 (0.96)`, `tier_consistency 24/25 (0.96)`, `cap_handling 3/3 (1.00)`, `retry 20/25`, `fallback 0/25`, `errors 1/25` (`429 RESOURCE_EXHAUSTED` on `FD001-T019`), `avg_latency 6865.3 ms`, `adv 2/4` (`(a)` hit `DuplicateTable` on pooled temp table — patched in `eval_agent.py` for future runs; `(b)` hit `429 RESOURCE_EXHAUSTED`).
- Why: Unedited eval artifacts prove the deterministic validator, retry loop, template fallback, and rule-based tier isolation actually work under real rate limits and messy LLM outputs.
- Tradeoffs / what we gave up: Free-tier quota limits caused 1 Gemini run error and elevated Groq latency; Gemini temp-table adversarial `(a)` needs a clean re-run once quota resets.
- Files touched: `eval/agent_eval.jsonl`, `backend/agent/eval_agent.py`, `results/sprint5_agent_eval.json`, `README.md`, `docs/PROGRESS.md`
- Status: active
