-- AutoSense AI — PostgreSQL 16 + pgvector schema (Slice 1 + Sprint 2 + Sprint 4 RAG)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS engines (
    id         VARCHAR(32) PRIMARY KEY,
    dataset    VARCHAR(10) NOT NULL,
    split      VARCHAR(10) NOT NULL CHECK (split IN ('train', 'test')),
    unit_id    INT NOT NULL,
    status     VARCHAR(20) NOT NULL DEFAULT 'unscored'
                   CHECK (status IN ('healthy', 'warning', 'critical', 'unscored')),
    last_cycle INT NOT NULL DEFAULT 0 CHECK (last_cycle >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sensor_readings (
    id          BIGSERIAL PRIMARY KEY,
    engine_id   VARCHAR(32) NOT NULL REFERENCES engines(id) ON DELETE CASCADE,
    cycle       INT NOT NULL CHECK (cycle >= 1),
    op1         DOUBLE PRECISION,
    op2         DOUBLE PRECISION,
    op3         DOUBLE PRECISION,
    s1          DOUBLE PRECISION,
    s2          DOUBLE PRECISION,
    s3          DOUBLE PRECISION,
    s4          DOUBLE PRECISION,
    s5          DOUBLE PRECISION,
    s6          DOUBLE PRECISION,
    s7          DOUBLE PRECISION,
    s8          DOUBLE PRECISION,
    s9          DOUBLE PRECISION,
    s10         DOUBLE PRECISION,
    s11         DOUBLE PRECISION,
    s12         DOUBLE PRECISION,
    s13         DOUBLE PRECISION,
    s14         DOUBLE PRECISION,
    s15         DOUBLE PRECISION,
    s16         DOUBLE PRECISION,
    s17         DOUBLE PRECISION,
    s18         DOUBLE PRECISION,
    s19         DOUBLE PRECISION,
    s20         DOUBLE PRECISION,
    s21         DOUBLE PRECISION,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_sensor_readings_engine_cycle UNIQUE (engine_id, cycle)
);

CREATE INDEX IF NOT EXISTS idx_sensor_readings_engine_cycle_desc
    ON sensor_readings (engine_id, cycle DESC);

CREATE TABLE IF NOT EXISTS predictions (
    id            BIGSERIAL PRIMARY KEY,
    engine_id     VARCHAR(32) NOT NULL REFERENCES engines(id) ON DELETE CASCADE,
    cycle         INT NOT NULL CHECK (cycle >= 1),
    predicted_rul DOUBLE PRECISION NOT NULL CHECK (predicted_rul >= 0),
    is_rul_capped BOOLEAN NOT NULL DEFAULT FALSE,
    anomaly_score DOUBLE PRECISION NOT NULL CHECK (anomaly_score >= 0 AND anomaly_score <= 1),
    health_index  DOUBLE PRECISION NOT NULL CHECK (health_index >= 0 AND health_index <= 100),
    model_version VARCHAR(100) NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_predictions_engine_cycle_version UNIQUE (engine_id, cycle, model_version)
);

CREATE INDEX IF NOT EXISTS idx_predictions_engine_cycle_desc
    ON predictions (engine_id, cycle DESC);

CREATE TABLE IF NOT EXISTS engine_explanations (
    id            BIGSERIAL PRIMARY KEY,
    engine_id     VARCHAR(32) NOT NULL REFERENCES engines(id) ON DELETE CASCADE,
    cycle         INT NOT NULL CHECK (cycle >= 1),
    model_version VARCHAR(100) NOT NULL,
    base_value    DOUBLE PRECISION NOT NULL,
    top_features  JSONB NOT NULL,
    caption       TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_engine_explanations_engine_cycle_version UNIQUE (engine_id, cycle, model_version)
);

CREATE INDEX IF NOT EXISTS idx_engine_explanations_engine_cycle_desc
    ON engine_explanations (engine_id, cycle DESC);

-- Sprint 4: RAG Knowledge Base tables (documents + chunks with HNSW & GIN indexes)
CREATE TABLE IF NOT EXISTS documents (
    id             BIGSERIAL PRIMARY KEY,
    doc_key        VARCHAR(64) NOT NULL UNIQUE,
    title          TEXT NOT NULL,
    source_url     TEXT NOT NULL,
    license        VARCHAR(120) NOT NULL,
    content_hash   VARCHAR(64) NOT NULL,
    page_count     INT NOT NULL CHECK (page_count >= 1),
    date_retrieved VARCHAR(20) NOT NULL,
    chunk_config   VARCHAR(64) NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,
    document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page            INT NOT NULL CHECK (page >= 1),
    chunk_index     INT NOT NULL CHECK (chunk_index >= 0),
    text            TEXT NOT NULL,
    embedding_model VARCHAR(120) NOT NULL,
    embedding_dim   INT NOT NULL CHECK (embedding_dim > 0),
    embedding       vector(384) NOT NULL,
    search_tsv      tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_chunks_doc_page_idx UNIQUE (document_id, page, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv_gin
    ON chunks USING gin (search_tsv);

-- Sprint 5-6: LangGraph Decision Agent persistence tables
CREATE TABLE IF NOT EXISTS agent_runs (
    id             VARCHAR(64) PRIMARY KEY,
    engine_id      VARCHAR(32) NOT NULL,
    thread_id      VARCHAR(64) NOT NULL,
    status         VARCHAR(32) NOT NULL
                       CHECK (status IN ('running', 'awaiting_approval', 'completed', 'approved', 'rejected', 'edited', 'failed')),
    provider       VARCHAR(32),
    model          VARCHAR(100),
    error_message  TEXT,
    facts_snapshot JSONB,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_engine_created
    ON agent_runs (engine_id, created_at DESC);

CREATE TABLE IF NOT EXISTS agent_steps (
    id             BIGSERIAL PRIMARY KEY,
    run_id         VARCHAR(64) NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    node           VARCHAR(64) NOT NULL,
    status         VARCHAR(24) NOT NULL,
    input_summary  TEXT NOT NULL,
    output_summary TEXT NOT NULL,
    latency_ms     INT NOT NULL CHECK (latency_ms >= 0),
    tokens_in      INT,
    tokens_out     INT,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_agent_steps_run_id
    ON agent_steps (run_id, id ASC);

CREATE TABLE IF NOT EXISTS recommendations (
    id               BIGSERIAL PRIMARY KEY,
    run_id           VARCHAR(64) NOT NULL UNIQUE REFERENCES agent_runs(id) ON DELETE CASCADE,
    engine_id        VARCHAR(32) NOT NULL,
    tier             VARCHAR(32) NOT NULL,
    triggered_rules  JSONB NOT NULL,
    rule_strength    VARCHAR(32) NOT NULL,
    explanation      JSONB NOT NULL,
    validation       JSONB NOT NULL,
    research_context JSONB NOT NULL,
    facts_snapshot   JSONB NOT NULL,
    approval_status  VARCHAR(24) NOT NULL
                         CHECK (approval_status IN ('auto_finalized', 'pending', 'approved', 'rejected', 'edited')),
    reviewer         VARCHAR(100),
    review_notes     TEXT,
    reviewed_at      TIMESTAMPTZ,
    provider         VARCHAR(32),
    model            VARCHAR(100),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_recommendations_engine_created
    ON recommendations (engine_id, created_at DESC);
