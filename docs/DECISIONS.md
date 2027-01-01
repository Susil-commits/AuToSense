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
