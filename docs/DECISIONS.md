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
