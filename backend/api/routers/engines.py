"""Engine, prediction, explanation, and telemetry endpoints (/api/v1/engines/*)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.schemas import (
    EngineDetail,
    EngineExplanationResponse,
    EngineListResponse,
    EnginePredictionResponse,
    EngineSummary,
    EngineTelemetryResponse,
    ShapFeatureAttribution,
    TelemetryPoint,
)
from db.models import Engine, EngineExplanation, Prediction, SensorReading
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


def _latest_predictions_map(db: Session, engine_ids: list[str]) -> dict[str, Prediction]:
    """Fetch latest stored Prediction per engine_id without N+1 queries."""
    if not engine_ids:
        return {}
    rows = db.scalars(
        select(Prediction)
        .where(Prediction.engine_id.in_(engine_ids))
        .order_by(Prediction.engine_id.asc(), Prediction.cycle.desc(), Prediction.created_at.desc())
    ).all()
    latest: dict[str, Prediction] = {}
    for row in rows:
        if row.engine_id not in latest:
            latest[row.engine_id] = row
    return latest


def _format_rul_display(predicted_rul: float, is_capped: bool) -> str:
    if is_capped:
        return f"{int(round(predicted_rul))}+"
    return f"{predicted_rul:.1f}"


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
    pred_map = _latest_predictions_map(db, [e.id for e in engines])

    counts: dict[str, int] = {
        "healthy": 0,
        "warning": 0,
        "critical": 0,
        "unscored": 0,
    }
    summaries: list[EngineSummary] = []
    for eng in engines:
        counts[eng.status] = counts.get(eng.status, 0) + 1
        pred = pred_map.get(eng.id)
        summaries.append(
            EngineSummary(
                id=eng.id,
                dataset=eng.dataset,
                split=eng.split,  # type: ignore[arg-type]
                unit_id=eng.unit_id,
                status=eng.status,  # type: ignore[arg-type]
                last_cycle=eng.last_cycle,
                predicted_rul=pred.predicted_rul if pred else None,
                is_rul_capped=bool(pred.is_rul_capped) if pred else False,
                anomaly_score=pred.anomaly_score if pred else None,
                health_index=pred.health_index if pred else None,
                model_version=pred.model_version if pred else None,
            )
        )

    return EngineListResponse(
        engines=summaries,
        total=len(summaries),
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
    pred = _latest_predictions_map(db, [engine_id]).get(engine_id)

    return EngineDetail(
        id=eng.id,
        dataset=eng.dataset,
        split=eng.split,  # type: ignore[arg-type]
        unit_id=eng.unit_id,
        status=eng.status,  # type: ignore[arg-type]
        last_cycle=eng.last_cycle,
        predicted_rul=pred.predicted_rul if pred else None,
        is_rul_capped=bool(pred.is_rul_capped) if pred else False,
        anomaly_score=pred.anomaly_score if pred else None,
        health_index=pred.health_index if pred else None,
        model_version=pred.model_version if pred else None,
        reading_count=int(reading_count),
        active_sensors=active_sensors,
        created_at=eng.created_at,
    )


@router.get("/{engine_id}/prediction", response_model=EnginePredictionResponse)
def get_engine_prediction(
    engine_id: str, db: Session = Depends(get_db)
) -> EnginePredictionResponse:
    eng = db.get(Engine, engine_id)
    if eng is None:
        raise HTTPException(status_code=404, detail=f"Engine '{engine_id}' not found")

    pred = _latest_predictions_map(db, [engine_id]).get(engine_id)
    if pred is None:
        raise HTTPException(
            status_code=404,
            detail=f"No prediction stored for engine '{engine_id}'",
        )

    return EnginePredictionResponse(
        engine_id=pred.engine_id,
        cycle=pred.cycle,
        predicted_rul=pred.predicted_rul,
        is_rul_capped=bool(pred.is_rul_capped),
        rul_display=_format_rul_display(pred.predicted_rul, bool(pred.is_rul_capped)),
        anomaly_score=pred.anomaly_score,
        health_index=pred.health_index,
        status=eng.status,  # type: ignore[arg-type]
        model_version=pred.model_version,
        created_at=pred.created_at,
    )


@router.get("/{engine_id}/explanation", response_model=EngineExplanationResponse)
def get_engine_explanation(
    engine_id: str, db: Session = Depends(get_db)
) -> EngineExplanationResponse:
    eng = db.get(Engine, engine_id)
    if eng is None:
        raise HTTPException(status_code=404, detail=f"Engine '{engine_id}' not found")

    expl = db.scalars(
        select(EngineExplanation)
        .where(EngineExplanation.engine_id == engine_id)
        .order_by(EngineExplanation.cycle.desc(), EngineExplanation.created_at.desc())
        .limit(1)
    ).first()
    if expl is None:
        raise HTTPException(
            status_code=404,
            detail=f"No SHAP explanation stored for engine '{engine_id}'",
        )

    return EngineExplanationResponse(
        engine_id=expl.engine_id,
        cycle=expl.cycle,
        model_version=expl.model_version,
        base_value=expl.base_value,
        top_features=[ShapFeatureAttribution.model_validate(item) for item in expl.top_features],
        caption=expl.caption,
        created_at=expl.created_at,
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
