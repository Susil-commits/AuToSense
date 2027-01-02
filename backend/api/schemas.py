"""Pydantic response schemas for AutoSense AI FastAPI v1."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

EngineStatus = Literal["healthy", "warning", "critical", "unscored"]
EngineSplit = Literal["train", "test"]


class HealthResponse(BaseModel):
    status: str


class EngineSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    dataset: str
    split: EngineSplit
    unit_id: int
    status: EngineStatus
    last_cycle: int
    predicted_rul: float | None = None
    is_rul_capped: bool = False
    anomaly_score: float | None = None
    health_index: float | None = None
    model_version: str | None = None


class EngineListResponse(BaseModel):
    engines: list[EngineSummary]
    total: int
    counts_by_status: dict[str, int]


class FleetSummaryResponse(BaseModel):
    dataset: str | None = None
    split: str | None = None
    total: int
    scored: int
    healthy: int
    warning: int
    critical: int
    unscored: int
    capped_rul_count: int


class EngineDetail(EngineSummary):
    reading_count: int
    active_sensors: list[str]
    created_at: datetime


class EnginePredictionResponse(BaseModel):
    engine_id: str
    cycle: int
    predicted_rul: float
    is_rul_capped: bool
    rul_display: str
    anomaly_score: float
    health_index: float
    status: EngineStatus
    model_version: str
    created_at: datetime


class ShapFeatureAttribution(BaseModel):
    feature: str
    shap_value: float
    feature_value: float
    direction: Literal["protective", "risk_increasing"]


class EngineExplanationResponse(BaseModel):
    engine_id: str
    cycle: int
    model_version: str
    base_value: float
    top_features: list[ShapFeatureAttribution]
    caption: str
    created_at: datetime


class TelemetryPoint(BaseModel):
    cycle: int
    op1: float | None = None
    op2: float | None = None
    op3: float | None = None
    sensors: dict[str, float]


class EngineTelemetryResponse(BaseModel):
    engine_id: str
    total_points: int
    available_sensors: list[str]
    readings: list[TelemetryPoint]


RetrievalStage = Literal["vector", "text", "hybrid_rrf", "hybrid_rerank"]


class KnowledgeDocumentSummary(BaseModel):
    id: int
    doc_key: str
    title: str
    source_url: str
    license: str
    page_count: int
    chunk_count: int
    date_retrieved: str
    chunk_config: str


class KnowledgeDocumentsResponse(BaseModel):
    documents: list[KnowledgeDocumentSummary]
    total: int


class KnowledgeSearchResult(BaseModel):
    chunk_id: int
    document_id: int
    doc_key: str
    document_title: str
    page: int
    chunk_index: int
    source_url: str
    license: str
    chunk_text: str
    vector_score: float | None = None
    text_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    retrieval_stage: str


class KnowledgeSearchResponse(BaseModel):
    query: str
    mode: RetrievalStage
    k: int
    total_results: int
    results: list[KnowledgeSearchResult]
