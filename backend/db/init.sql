-- AutoSense AI — PostgreSQL 16 + pgvector schema (Slice 1 + Sprint 2)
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
