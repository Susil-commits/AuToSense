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
