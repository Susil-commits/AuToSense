"""Fleet-level aggregation endpoint (/api/v1/fleet/summary)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.routers.engines import _latest_predictions_map
from api.schemas import FleetSummaryResponse
from db.models import Engine
from db.session import get_db

router = APIRouter(prefix="/fleet", tags=["fleet"])


@router.get("/summary", response_model=FleetSummaryResponse)
def get_fleet_summary(
    dataset: str | None = Query(default=None),
    split: str | None = Query(default=None, pattern="^(train|test)$"),
    db: Session = Depends(get_db),
) -> FleetSummaryResponse:
    stmt = select(Engine)
    if dataset:
        stmt = stmt.where(Engine.dataset == dataset)
    if split:
        stmt = stmt.where(Engine.split == split)

    engines = db.scalars(stmt).all()
    pred_map = _latest_predictions_map(db, [e.id for e in engines])

    counts = {"healthy": 0, "warning": 0, "critical": 0, "unscored": 0}
    capped_rul_count = 0
    for eng in engines:
        counts[eng.status] = counts.get(eng.status, 0) + 1
        pred = pred_map.get(eng.id)
        if pred and pred.is_rul_capped:
            capped_rul_count += 1

    scored = counts["healthy"] + counts["warning"] + counts["critical"]
    return FleetSummaryResponse(
        dataset=dataset,
        split=split,
        total=len(engines),
        scored=scored,
        healthy=counts["healthy"],
        warning=counts["warning"],
        critical=counts["critical"],
        unscored=counts["unscored"],
        capped_rul_count=capped_rul_count,
    )
