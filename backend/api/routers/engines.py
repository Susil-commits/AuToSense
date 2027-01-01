"""Engine and telemetry REST endpoints (/api/v1/engines/*)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.schemas import (
    EngineDetail,
    EngineListResponse,
    EngineSummary,
    EngineTelemetryResponse,
    TelemetryPoint,
)
from db.models import Engine, SensorReading
from db.session import get_db
from etl.config import SENSOR_COLUMNS

router = APIRouter(prefix="/engines", tags=["engines"])


def _active_sensors_for_engine(db: Session, engine_id: str) -> list[str]:
    """Return sensor columns that have at least one non-null value for an engine."""
    counts = [func.count(getattr(SensorReading, col)).label(col) for col in SENSOR_COLUMNS]
    row = db.execute(select(*counts).where(SensorReading.engine_id == engine_id)).mappings().first()
    if not row:
        return []
    return [col for col in SENSOR_COLUMNS if row[col] and row[col] > 0]


@router.get("", response_model=EngineListResponse)
def list_engines(
    dataset: str | None = Query(default=None),
    split: str | None = Query(default=None, pattern="^(train|test)$"),
    status: str | None = Query(default=None, pattern="^(healthy|warning|critical|unscored)$"),
    db: Session = Depends(get_db),
) -> EngineListResponse:
    stmt = select(Engine)
    if dataset:
        stmt = stmt.where(Engine.dataset == dataset)
    if split:
        stmt = stmt.where(Engine.split == split)
    if status:
        stmt = stmt.where(Engine.status == status)
    stmt = stmt.order_by(Engine.id.asc())

    engines = db.scalars(stmt).all()
    counts: dict[str, int] = {
        "healthy": 0,
        "warning": 0,
        "critical": 0,
        "unscored": 0,
    }
    for eng in engines:
        counts[eng.status] = counts.get(eng.status, 0) + 1

    return EngineListResponse(
        engines=[EngineSummary.model_validate(e) for e in engines],
        total=len(engines),
        counts_by_status=counts,
    )


@router.get("/{engine_id}", response_model=EngineDetail)
def get_engine(engine_id: str, db: Session = Depends(get_db)) -> EngineDetail:
    eng = db.get(Engine, engine_id)
    if eng is None:
        raise HTTPException(status_code=404, detail=f"Engine '{engine_id}' not found")

    reading_count = (
        db.scalar(select(func.count(SensorReading.id)).where(SensorReading.engine_id == engine_id))
        or 0
    )
    active_sensors = _active_sensors_for_engine(db, engine_id)

    return EngineDetail(
        id=eng.id,
        dataset=eng.dataset,
        split=eng.split,  # type: ignore[arg-type]
        unit_id=eng.unit_id,
        status=eng.status,  # type: ignore[arg-type]
        last_cycle=eng.last_cycle,
        reading_count=int(reading_count),
        active_sensors=active_sensors,
        created_at=eng.created_at,
    )


@router.get("/{engine_id}/telemetry", response_model=EngineTelemetryResponse)
def get_engine_telemetry(
    engine_id: str,
    sensors: str | None = Query(
        default=None,
        description="Comma-separated sensors (e.g. s2,s4,s11). Defaults to all active sensors.",
    ),
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> EngineTelemetryResponse:
    eng = db.get(Engine, engine_id)
    if eng is None:
        raise HTTPException(status_code=404, detail=f"Engine '{engine_id}' not found")

    available_sensors = _active_sensors_for_engine(db, engine_id)
    if sensors:
        requested = [s.strip() for s in sensors.split(",") if s.strip()]
        invalid = [s for s in requested if s not in SENSOR_COLUMNS]
        if invalid:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown sensor column(s): {invalid}",
            )
        selected_sensors = [s for s in requested if s in available_sensors]
    else:
        selected_sensors = available_sensors

    total_points = (
        db.scalar(select(func.count(SensorReading.id)).where(SensorReading.engine_id == engine_id))
        or 0
    )

    rows = db.scalars(
        select(SensorReading)
        .where(SensorReading.engine_id == engine_id)
        .order_by(SensorReading.cycle.asc())
        .offset(offset)
        .limit(limit)
    ).all()

    readings: list[TelemetryPoint] = []
    for row in rows:
        sensor_map: dict[str, float] = {}
        for col in selected_sensors:
            val = getattr(row, col)
            if val is not None:
                sensor_map[col] = float(val)
        readings.append(
            TelemetryPoint(
                cycle=row.cycle,
                op1=row.op1,
                op2=row.op2,
                op3=row.op3,
                sensors=sensor_map,
            )
        )

    return EngineTelemetryResponse(
        engine_id=engine_id,
        total_points=int(total_points),
        available_sensors=available_sensors,
        readings=readings,
    )
