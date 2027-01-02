"""Typed Pydantic schemas for the LangGraph decision agent, Facts, rules, and outputs."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ActionTier(str, Enum):
    """Deterministic internal triage tiers (NOT validated maintenance policies)."""

    MONITOR = "MONITOR"
    INCREASED_MONITORING = "INCREASED_MONITORING"
    SCHEDULE_INSPECTION = "SCHEDULE_INSPECTION"
    URGENT_REVIEW = "URGENT_REVIEW"


TIER_ORDER: dict[ActionTier, int] = {
    ActionTier.MONITOR: 0,
    ActionTier.INCREASED_MONITORING: 1,
    ActionTier.SCHEDULE_INSPECTION: 2,
    ActionTier.URGENT_REVIEW: 3,
}


def requires_human_approval(tier: ActionTier) -> bool:
    return TIER_ORDER[tier] >= TIER_ORDER[ActionTier.SCHEDULE_INSPECTION]


class FactItem(BaseModel):
    """Single atomic numeric or categorical fact with a stable citation ID."""

    fact_id: str
    label: str
    value: float | int | str | bool
    display: str


class SensorTrend(BaseModel):
    sensor: str
    physical_name: str
    unit: str | None = None
    start_cycle: int
    end_cycle: int
    start_value: float
    end_value: float
    delta: float
    fact_id: str


class ShapDriver(BaseModel):
    feature: str
    physical_name: str
    shap_value: float
    feature_value: float
    direction: Literal["protective", "risk_increasing"]
    fact_id: str


class ModelUncertainty(BaseModel):
    model_version: str
    test_raw_rmse: float
    test_raw_mae: float
    test_clipped_rmse: float
    test_clipped_mae: float
    rul_clip: int
    source_file: str = "results/sprint2_metrics.json"


class RetrievedEvidenceChunk(BaseModel):
    chunk_id: str  # stable citation ID, e.g. "chunk:123"
    db_chunk_id: int
    doc_key: str
    document_title: str
    page: int
    license: str
    source_url: str
    excerpt: str
    vector_score: float | None = None
    text_score: float | None = None
    rerank_score: float | None = None
    retrieval_stage: str


class EngineStateFact(BaseModel):
    engine_id: str
    dataset: str
    split: str
    cycle: int
    predicted_rul: float
    rul_display: str
    is_rul_capped: bool
    health_index: float
    anomaly_score: float
    status: str
    model_version: str


class Facts(BaseModel):
    """Complete deterministic source-of-truth snapshot passed to the LLM and persisted per run."""

    engine_state: EngineStateFact
    recent_trends: list[SensorTrend] = Field(default_factory=list)
    shap_drivers: list[ShapDriver] = Field(default_factory=list)
    model_uncertainty: ModelUncertainty
    fact_items: dict[str, FactItem] = Field(default_factory=dict)
    allowed_numbers: list[float] = Field(default_factory=list)
    trend_window: int = 20
    rag_query: str | None = None


class TriggeredRule(BaseModel):
    rule_id: str
    description: str
    threshold_summary: str
    tier: ActionTier


class DecisionResult(BaseModel):
    tier: ActionTier
    triggered_rules: list[TriggeredRule]
    requires_approval: bool
    rule_strength: Literal["strong_multi_signal", "single_threshold", "baseline_normal"]


class KeyDriverRef(BaseModel):
    statement: str
    fact_ids: list[str]


class EvidenceRef(BaseModel):
    statement: str
    chunk_ids: list[str]


class ExplanationDraft(BaseModel):
    """Structured LLM output validated deterministically before persisting or displaying."""

    tier: ActionTier
    risk_summary: str
    key_drivers: list[KeyDriverRef] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class ValidationResult(BaseModel):
    passed: bool
    errors: list[str] = Field(default_factory=list)
    checked_numbers: list[float] = Field(default_factory=list)
    unknown_numbers: list[float] = Field(default_factory=list)
    invalid_fact_ids: list[str] = Field(default_factory=list)
    invalid_chunk_ids: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    used_template_fallback: bool = False
    retry_count: int = 0


AgentIntent = Literal[
    "explain_this_engine",
    "why_this_tier",
    "what_does_research_say",
    "out_of_scope",
]


class AskResponse(BaseModel):
    engine_id: str
    question: str
    intent: AgentIntent
    answer: str
    cited_fact_ids: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    validation: ValidationResult
    provider: str
    model: str
    refused: bool = False


class ApprovalPayload(BaseModel):
    decision: Literal["approve", "reject", "edit"]
    reviewer: str = Field(default="operator", min_length=1, max_length=100)
    notes: str = Field(default="", max_length=2000)


class AgentStepRecord(BaseModel):
    node: str
    status: str
    input_summary: str
    output_summary: str
    latency_ms: int
    tokens_in: int | None = None
    tokens_out: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
