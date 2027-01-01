# AutoSense AI — Engineering Plan & System Design
*Prepared as a senior engineer / system design review of the uploaded blueprint — Sept 2026*

Your uploaded doc is already a strong architecture. I've stress-tested it against how the stack actually looks in mid‑2026 (LangGraph is now 1.0/LTS, Kafka has lighter-weight alternatives, AutoGen is deprecated, etc.), tightened the choices where a solo builder would otherwise burn 3 months on ops instead of on the AI, and turned it into something you can execute sprint‑by‑sprint. No invented numbers anywhere — every metric below is a placeholder you fill in after you actually run the experiment.

---

## 1. Dataset decision — locked

**NASA C‑MAPSS FD001 → FD002/003/004 progressively.**

Why this and not something else:
- It's the standard benchmark for Remaining Useful Life (RUL) prediction — every reviewer who knows PHM/ML will recognize it immediately, so your results are checkable against public leaderboards.
- FD001 = 100 train / 100 test trajectories, 1 operating condition, 1 fault mode → clean enough to get a full pipeline working in week one.
- FD002–FD004 add operating conditions and fault modes → gives you a genuine "generalization" experiment for your README instead of a one-off model.
- It's public domain, no licensing risk, small enough (few hundred MB) to commit metadata/splits (not raw CSVs) to Git.

Don't add a second telemetry dataset until FD001→FD004 fully works. Second dataset candidates for later (only if you want a "does it generalize across domains" story): NASA battery degradation dataset, or a bearing/vibration dataset (e.g., IMS/FEMTO) — same RUL problem shape, different physics.

For the RAG knowledge base, real, licensable sources only:
- NASA PHM Society conference papers (open access)
- FAA/EASA public airworthiness directives and maintenance advisory documents
- arXiv PHM / predictive-maintenance papers
- Public equipment manuals with permissive licenses

If you can't verify a document's license, don't ingest it. This is the one place a portfolio project can get you in real trouble.

---

## 2. Stack decisions, layer by layer — with the "why"

| Layer | Pick | Why this, specifically |
|---|---|---|
| Core language | Python 3.12 | Ecosystem match for every ML/AI library below; no reason to fight it. |
| Exploration | Pandas + Jupyter | Fast iteration for EDA before anything is "productionized." |
| Scalable ETL | **Polars first, PySpark only if you outgrow it** | The doc suggests PySpark by default — for a dataset that's a few hundred MB, PySpark is overhead you'll pay for in setup time and never benefit from. Polars is 10–30x faster than Pandas on a single machine and needs zero cluster. Keep PySpark as a documented "how I'd scale this" appendix, not day-1 tooling. |
| Data validation | **Pandera** (Pydantic for API schemas) | Great Expectations is powerful but heavy to configure for a solo project; Pandera gives you the same schema/range/null guarantees with far less YAML. |
| Operational DB | PostgreSQL 16+ | Correct call in the doc — one database for engines, predictions, alerts, agent runs. |
| Analytical storage | Parquet (local/MinIO, not S3 until deployment) | Correct call. Use `pyarrow` directly, don't add a table format (Iceberg/Delta) — unjustified complexity at this scale. |
| Vector store | **pgvector inside the same Postgres instance** | Confirmed still the right call in 2026 — pgvector supports HNSW indexing and can combine with Postgres full-text search for hybrid retrieval, so you get one database instead of Postgres + a separate vector DB. Don't add Pinecone/Weaviate; it doesn't add a skill, it adds an ops burden. |
| Streaming | **Redpanda instead of raw Apache Kafka** | This is my one real deviation from the doc. Redpanda is Kafka-API-compatible (same clients, same concepts, same résumé line: "built a Kafka-based streaming pipeline") but ships as a single binary with no ZooKeeper and no JVM — for a solo dev running this in Docker Compose on a laptop, that's the difference between "streaming works" and "I spent a week debugging ZooKeeper." If a recruiter asks "why not vanilla Kafka," your honest answer — "Redpanda is wire-compatible, I optimized for operational simplicity while keeping the same architecture" — is itself a good engineering-judgment story. |
| RUL models | Linear Regression → Random Forest → **XGBoost/LightGBM** as the primary, LSTM/Temporal CNN as an explicit stretch experiment | XGBoost/LightGBM remain the pragmatic default for tabular/rolling-window sensor features; deep sequence models are worth *one* comparison entry, not the default, because tree models on engineered features are usually competitive on C‑MAPPS and much cheaper to train/explain. |
| Anomaly detection | Isolation Forest, compared against One-Class SVM / Autoencoder | Doc's plan is sound as-is. |
| Explainability | SHAP | Correct, standard, and works directly with tree models — no debate here. |
| Experiment tracking | MLflow | Correct call, self-hostable, integrates cleanly with scikit-learn/XGBoost/LightGBM. |
| LLM orchestration | **LangGraph as the agent runtime; LangChain only for loaders/retrievers/embeddings glue** | Confirmed current in 2026: LangGraph hit its 1.0/LTS milestone and is the recommended layer for stateful, checkpointed, human-in-the-loop agent workflows; LangChain itself now builds its higher-level agents on top of LangGraph rather than competing with it. Avoid AutoGen — Microsoft has moved it into maintenance mode in favor of Microsoft Agent Framework, so it's a bad thing to have on a 2026 résumé as your "production" choice. CrewAI is a legitimate alternative but optimizes for fast prototyping over the explicit state/approval control your decision-engine (§21 of your doc) needs — LangGraph is the right fit for *this* project specifically. |
| LLM provider | Claude (Sonnet-class) or an open model via vLLM for the LoRA/QLoRA experiments | Use a hosted API for the agent's reasoning/explanation calls (cheap to iterate); use a small open-weights model (e.g., a 7–8B class model) for the actual LoRA/QLoRA fine-tuning experiment, since that's the whole point of §22–23 in your doc — full fine-tuning of a frontier hosted model isn't possible or the point. |
| Observability (AI) | Langfuse | Confirmed still correct — Langfuse has first-class LangGraph integration for visualizing agent graphs/traces, which is exactly what §24 of your doc wants. |
| Observability (infra) | Prometheus + Grafana + Alertmanager | No changes — this is the standard, correct choice and nothing beats it at this layer. |
| Backend | FastAPI | Correct — async-native, typed, pairs naturally with Pydantic validation and SSE/WebSocket streaming. |
| Frontend | React + TypeScript + Tailwind + shadcn/ui + Recharts | See UI section below for the reasoning. |
| Packaging | Docker Compose locally → selective AWS deployment | Correct, keep it exactly as scoped in your doc (don't deploy Kafka/Redpanda to AWS unless you truly need it running 24/7 — an ECS task that replays on-demand is cheaper and just as demonstrable). |

**Net changes vs. your uploaded doc:** swap PySpark→Polars-by-default, swap Kafka→Redpanda, keep everything else. Both changes reduce your infrastructure surface area without removing a single line from your résumé story — you still get "streaming pipeline," "Kafka-compatible," "scalable ETL," just without weeks lost to cluster babysitting.

---

## 3. How each layer tackles its piece of the problem

- **Data engineering (Raw→Bronze→Silver→Gold):** exists so your ML features are provably derived from validated data, not `df.dropna()`. This is what makes the RUL/anomaly numbers defensible later — if a reviewer asks "how do you know sensor 4 wasn't corrupted," you have an answer with a validation report attached.
- **ML layer (RUL + anomaly + health index):** answers "what's happening / what's next" with numbers your agent can cite, not numbers an LLM invents. The separation you already have in §20 — *ML predicts, DB stores facts, LLM explains* — is the single most important architectural decision in the whole document. Keep it as a hard rule, not a guideline.
- **Explainability (SHAP):** answers "why" with feature attributions computed from the actual trained model, so the agent's "primary contributing signals" section is never hand-written.
- **RAG (pgvector + hybrid search + reranking):** grounds "what should an engineer do" in real maintenance/engineering literature instead of LLM prior knowledge, and gives you citations you can show in the UI.
- **LangGraph agent:** the actual reasoning loop — router → tool calls → confidence check → human-approval branch → decision. This is what turns "a chatbot on top of a CSV" into "a decision-support system," and it's the part hiring managers for AI Engineer roles will actually probe you on, so be ready to explain every node.
- **Decision engine (rules + LLM hybrid, §21):** keeps safety-critical thresholds deterministic. This single design choice is what separates a defensible "decision intelligence platform" from a demo that happens to sound confident.
- **Langfuse + Prometheus/Grafana:** two different observability jobs — Langfuse traces *why the AI decided what it decided* (tokens, retrieval quality, tool calls); Prometheus/Grafana track *whether the system is healthy* (latency, throughput, errors). Keep them conceptually separate in your docs, because conflating them is a common interview red flag.

---

## 4. UI / UX design plan

**Design language:** Industrial-technical, not consumer-SaaS. Think aircraft maintenance / ops-center dashboard, not a marketing landing page — dense information, high contrast for status, restrained color use so red/amber/green actually mean something.

**Design tokens (starting point):**
- Base: near-black surface (`#0B0E14`) with a slightly lighter panel tone (`#131722`) — dark mode by default, this is an operations tool used for long stretches.
- Status colors reserved *exclusively* for health/risk states: green `#22C55E` (healthy), amber `#F59E0B` (warning), red `#EF4444` (critical) — never used decoratively elsewhere in the UI, so they stay meaningful at a glance.
- Accent: one cool blue (`#3B82F6`) for interactive elements/links only.
- Typography: a monospace or semi-mono face (e.g., IBM Plex Mono / JetBrains Mono) for all numeric telemetry and IDs — reinforces "this is instrument data," and a clean grotesk (Inter) for prose/labels.
- Charts: Recharts with a consistent muted palette; never rainbow-color a sensor chart — one hue per series, status colors reserved for thresholds/bands only.

**Screens (six, matching your doc, with concrete layout notes):**

1. **Fleet Dashboard** — top: three big status tiles (Healthy/Warning/Critical counts, live from the DB). Below: a sortable/filterable engine table (ID, RUL, health score, last anomaly, status badge) — this table *is* the product; don't bury it under decoration. A small sparkline per row showing recent health trend.
2. **Engine Detail** — left column: sensor time-series (multi-select which sensors to overlay); right column: three stacked cards — RUL (large number + trend arrow), Anomaly status (badge + score), Health index (radial gauge 0–100). All numbers sourced live from `/api/v1/engines/{id}/*`, never hardcoded in the frontend.
3. **Explainability** — horizontal bar chart of SHAP feature contributions for the *current* prediction, sourced from `/api/v1/engines/{id}/explanation`. Include a one-line auto-generated caption ("Sensor 11 and Sensor 4 are the largest contributors to this RUL estimate") so non-ML users don't need to read a bar chart cold.
4. **AI Investigator** — chat-style panel, but each AI turn renders as a visible step trace (Telemetry checked ✓ → RUL checked ✓ → SHAP checked ✓ → Knowledge retrieved ✓ → Conclusion), not just a paragraph — this is your best "I built a real agent, not a wrapper" screen, so make the tool-call trace impossible to miss. Stream it via SSE so the steps appear as they actually execute.
5. **Maintenance Recommendation** — structured card, not free text: Risk / Evidence (retrieved doc snippets with source links) / Recommended action / Confidence / Sources. This is the "decision intelligence" deliverable — treat it like a report, not a chat bubble.
6. **Observability** — agent latency, RAG latency, token usage, failed tool calls, retrieval scores — pull these from Langfuse/Prometheus via your own API, don't reimplement Grafana inside React; a simple metrics summary panel plus a link/embed to the real Grafana dashboard is more honest and less work.

**Build order for frontend:** Fleet Dashboard → Engine Detail → Explainability → AI Investigator → Recommendation → Observability. Each screen should work against real API responses from day one — build them against your FastAPI mock/dev server, never against hardcoded JSON that "looks right," or you'll end up with a UI that lies about the system.

---

## 5. Build order (condensed — full 14-phase breakdown from your doc still stands)

| Sprint | Deliverable |
|---|---|
| 1 | NASA data → validated ETL (Bronze/Silver/Gold) → Postgres + Parquet |
| 2 | RUL + anomaly models → measured baseline metrics → SHAP |
| 3 | Redpanda → telemetry replay service → real-time inference path |
| 4 | Document ingestion → embeddings → pgvector → hybrid retrieval + reranking |
| 5 | LangChain tool/retriever glue → LangGraph agent (router→tools→decision) |
| 6 | LLM decision support with structured outputs + enforced citations |
| 7 | LoRA/QLoRA domain-adaptation experiment on a small open model, measured against base/RAG |
| 8 | Langfuse instrumentation across LLM/RAG/tools/agent nodes |
| 9 | FastAPI versioned APIs + React dashboard (six screens above) + SSE |
| 10 | Docker Compose → CI/CD → selective AWS deploy → Prometheus/Grafana/Alertmanager → docs |

---

## 6. The one non-negotiable rule

Every number in your README — MAE, RMSE, precision, Recall@5, tool success rate, latency, token cost — is a placeholder until you've actually run the experiment that produces it. If a reviewer can't reproduce a number from your code, don't publish it. This is what separates "AI Builder" from "prompt-engineered demo," and it's the single cheapest thing you can do to make this project credible.

---

*Want next: a repo scaffold (folder structure + starter FastAPI/LangGraph skeleton) or a wireframe mockup of the Fleet Dashboard / AI Investigator screens as an interactive artifact? Say which and I'll build it.*
