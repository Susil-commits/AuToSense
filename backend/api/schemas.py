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


class EngineListResponse(BaseModel):
    engines: list[EngineSummary]
    total: int
    counts_by_status: dict[str, int]


class EngineDetail(EngineSummary):
    reading_count: int
    active_sensors: list[str]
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
