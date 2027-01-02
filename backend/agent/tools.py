"""Deterministic data-access tools for the AutoSense AI LangGraph decision agent.

Hard rule: Every tool reads directly from Postgres, committed metrics JSON, or the
RAG retriever. The LLM never invents or computes numbers.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from agent.schemas import (
    EngineStateFact,
    FactItem,
    Facts,
    ModelUncertainty,
    RetrievedEvidenceChunk,
    SensorTrend,
    ShapDriver,
)
from db.models import Engine, EngineExplanation, Prediction, SensorReading
from db.session import SessionLocal
from domain.sensor_names import SENSOR_CHANNEL_INFO, describe_feature
from etl.config import REPO_ROOT
from rag.retriever import RetrievedChunk, retrieve

SPRINT2_METRICS_PATH = REPO_ROOT / "results" / "sprint2_metrics.json"
DEFAULT_TREND_WINDOW = 20
DEFAULT_RAG_K = 4


class EngineDataMissingError(LookupError):
    """Raised when an engine or required prediction/explanation row is absent."""


def _format_rul_display(predicted_rul: float, is_capped: bool) -> str:
    if is_capped:
        return f"{int(round(predicted_rul))}+"
    return f"{predicted_rul:.1f}"


def get_engine_state(engine_id: str, db: Session | None = None) -> EngineStateFact:
    """Fetch stored engine status + latest prediction from Postgres."""
    owns = db is None
    session = db or SessionLocal()
    try:
        eng = session.get(Engine, engine_id)
        if eng is None:
            raise EngineDataMissingError(f"Engine '{engine_id}' not found in Postgres.")

        pred = session.scalars(
            select(Prediction)
            .where(Prediction.engine_id == engine_id)
            .order_by(Prediction.cycle.desc(), Prediction.created_at.desc())
            .limit(1)
        ).first()
        if pred is None:
            raise EngineDataMissingError(
                f"No stored ML prediction found for engine '{engine_id}' "
                f"(split={eng.split}, status={eng.status})."
            )

        capped = bool(pred.is_rul_capped)
        return EngineStateFact(
            engine_id=eng.id,
            dataset=eng.dataset,
            split=eng.split,
            cycle=int(pred.cycle),
            predicted_rul=round(float(pred.predicted_rul), 2),
            rul_display=_format_rul_display(float(pred.predicted_rul), capped),
            is_rul_capped=capped,
            health_index=round(float(pred.health_index), 2),
            anomaly_score=round(float(pred.anomaly_score), 4),
            status=eng.status,
            model_version=pred.model_version,
        )
    finally:
        if owns:
            session.close()


def get_recent_trend(
    engine_id: str,
    window: int = DEFAULT_TREND_WINDOW,
    sensors: list[str] | None = None,
    db: Session | None = None,
) -> list[SensorTrend]:
    """Compute exact start/end/delta facts over the last `window` telemetry cycles."""
    owns = db is None
    session = db or SessionLocal()
    try:
        rows = session.scalars(
            select(SensorReading)
            .where(SensorReading.engine_id == engine_id)
            .order_by(SensorReading.cycle.desc())
            .limit(max(2, window))
        ).all()
        if len(rows) < 2:
            return []

        rows_asc = list(reversed(rows))
        first, last = rows_asc[0], rows_asc[-1]
        target_sensors = sensors or ["s3", "s4", "s11", "s2", "s7", "s12"]
        trends: list[SensorTrend] = []

        for s in target_sensors:
            if s not in SENSOR_CHANNEL_INFO:
                continue
            v_start = getattr(first, s, None)
            v_end = getattr(last, s, None)
            if v_start is None or v_end is None:
                continue
            info = SENSOR_CHANNEL_INFO[s]
            delta = round(float(v_end) - float(v_start), 4)
            trends.append(
                SensorTrend(
                    sensor=s,
                    physical_name=info.label,
                    unit=info.unit,
                    start_cycle=int(first.cycle),
                    end_cycle=int(last.cycle),
                    start_value=round(float(v_start), 4),
                    end_value=round(float(v_end), 4),
                    delta=delta,
                    fact_id=f"trend:{s}_delta",
                )
            )
        return trends
    finally:
        if owns:
            session.close()


def get_explanation(
    engine_id: str,
    top_k: int = 5,
    db: Session | None = None,
) -> list[ShapDriver]:
    """Fetch stored top-k SHAP attributions enriched with plain-language sensor names."""
    owns = db is None
    session = db or SessionLocal()
    try:
        expl = session.scalars(
            select(EngineExplanation)
            .where(EngineExplanation.engine_id == engine_id)
            .order_by(EngineExplanation.cycle.desc(), EngineExplanation.created_at.desc())
            .limit(1)
        ).first()
        if expl is None:
            return []

        drivers: list[ShapDriver] = []
        for idx, item in enumerate(expl.top_features[:top_k], start=1):
            feat = str(item["feature"])
            drivers.append(
                ShapDriver(
                    feature=feat,
                    physical_name=describe_feature(feat),
                    shap_value=round(float(item["shap_value"]), 2),
                    feature_value=round(float(item["feature_value"]), 4),
                    direction=item["direction"],
                    fact_id=f"shap:{idx}:{feat}",
                )
            )
        return drivers
    finally:
        if owns:
            session.close()


def get_model_uncertainty() -> ModelUncertainty:
    """Read real test RMSE/MAE metrics from committed results/sprint2_metrics.json."""
    if not SPRINT2_METRICS_PATH.exists():
        raise FileNotFoundError(f"Missing committed metrics file: {SPRINT2_METRICS_PATH}")
    data = json.loads(SPRINT2_METRICS_PATH.read_text(encoding="utf-8"))
    raw = data["headline_test_metrics_raw_rul"]
    clipped = data["secondary_test_metrics_clipped125"]
    return ModelUncertainty(
        model_version=str(raw["model_version"]),
        test_raw_rmse=round(float(raw["rmse"]), 2),
        test_raw_mae=round(float(raw["mae"]), 2),
        test_clipped_rmse=round(float(clipped["rmse"]), 2),
        test_clipped_mae=round(float(clipped["mae"]), 2),
        rul_clip=int(data["rul_clip"]),
    )


def build_rag_query_from_facts(facts: Facts) -> str:
    """Build deterministic RAG search query purely from SHAP physical names + status."""
    sensor_phrases = [d.physical_name for d in facts.shap_drivers[:2]]
    if sensor_phrases:
        return (
            f"turbofan remaining useful life degradation {' '.join(sensor_phrases)} "
            f"{facts.engine_state.status} condition-based maintenance"
        )
    return f"turbofan remaining useful life {facts.engine_state.status} degradation prognostics"


def retrieve_context(
    facts: Facts,
    k: int = DEFAULT_RAG_K,
    retriever_fn: Callable[..., list[RetrievedChunk]] | None = None,
) -> tuple[str, list[RetrievedEvidenceChunk]]:
    """Retrieve grounded research chunks using the deterministic hybrid_rerank retriever."""
    query = build_rag_query_from_facts(facts)
    fn = retriever_fn or retrieve
    raw_hits = fn(query=query, k=k, mode="hybrid_rerank")

    chunks: list[RetrievedEvidenceChunk] = []
    for h in raw_hits:
        excerpt = h.chunk_text[:600].strip()
        if len(h.chunk_text) > 600:
            excerpt += "…"
        chunks.append(
            RetrievedEvidenceChunk(
                chunk_id=f"chunk:{h.chunk_id}",
                db_chunk_id=int(h.chunk_id),
                doc_key=h.doc_key,
                document_title=h.document_title,
                page=int(h.page),
                license=h.license,
                source_url=h.source_url,
                excerpt=excerpt,
                vector_score=h.vector_score,
                text_score=h.text_score,
                rerank_score=h.rerank_score,
                retrieval_stage=h.retrieval_stage,
            )
        )
    return query, chunks


def _register_number(bag: set[float], value: float | int) -> None:
    v = float(value)
    bag.add(round(v, 4))
    bag.add(round(abs(v), 4))


def assemble_facts(
    engine_id: str,
    trend_window: int = DEFAULT_TREND_WINDOW,
    db: Session | None = None,
) -> Facts:
    """Assemble the complete typed `Facts` object with stable IDs and allowed numeric values."""
    state = get_engine_state(engine_id, db=db)
    drivers = get_explanation(engine_id, top_k=5, db=db)

    # Trend top SHAP base sensors first (fallback to standard core gas-path sensors)
    driver_bases: list[str] = []
    for d in drivers:
        base = d.feature.split("_")[0]
        if base in SENSOR_CHANNEL_INFO and base not in driver_bases:
            driver_bases.append(base)
    trends = get_recent_trend(
        engine_id,
        window=trend_window,
        sensors=driver_bases[:4] or ["s3", "s4", "s11", "s2"],
        db=db,
    )
    uncertainty = get_model_uncertainty()

    fact_items: dict[str, FactItem] = {}
    allowed_nums: set[float] = set()

    def _add(fid: str, label: str, val: float | int | str | bool, display: str) -> None:
        fact_items[fid] = FactItem(fact_id=fid, label=label, value=val, display=display)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            _register_number(allowed_nums, val)

    _add("engine:cycle", "Current observed cycle", state.cycle, f"{state.cycle}")
    _add(
        "engine:rul",
        "Predicted RUL (cycles)",
        state.predicted_rul,
        state.rul_display,
    )
    _add(
        "engine:health_index",
        "Health index (0-100, heuristic)",
        state.health_index,
        f"{state.health_index:.1f}",
    )
    _add(
        "engine:anomaly_score",
        "Anomaly score (0-1)",
        state.anomaly_score,
        f"{state.anomaly_score:.3f}",
    )
    _add("engine:status", "Rule-based operational status", state.status, state.status.upper())
    _add(
        "engine:is_rul_capped",
        "RUL at training cap",
        state.is_rul_capped,
        "125+" if state.is_rul_capped else "false",
    )
    _add(
        "model:test_raw_rmse",
        "Model test raw RUL RMSE (cycles)",
        uncertainty.test_raw_rmse,
        f"{uncertainty.test_raw_rmse:.2f}",
    )
    _add(
        "model:test_raw_mae",
        "Model test raw RUL MAE (cycles)",
        uncertainty.test_raw_mae,
        f"{uncertainty.test_raw_mae:.2f}",
    )
    _add(
        "model:rul_clip",
        "Piecewise-linear RUL training cap",
        uncertainty.rul_clip,
        f"{uncertainty.rul_clip}",
    )
    _add("window:trend_cycles", "Recent trend window length", trend_window, f"{trend_window}")

    for t in trends:
        _add(
            t.fact_id,
            f"{t.physical_name} delta (cycles {t.start_cycle}-{t.end_cycle})",
            t.delta,
            f"{t.delta:+.4f}",
        )
        _register_number(allowed_nums, t.start_cycle)
        _register_number(allowed_nums, t.end_cycle)
        _register_number(allowed_nums, t.start_value)
        _register_number(allowed_nums, t.end_value)

    for d in drivers:
        _add(
            d.fact_id,
            f"SHAP attribution for {d.physical_name} ({d.direction})",
            d.shap_value,
            f"{d.shap_value:+.2f}",
        )
        _register_number(allowed_nums, d.feature_value)

    # Also allow rule threshold constants referenced in rule explanations
    for threshold in (0, 15, 30, 40, 60, 70, 75, 100, 125, 0.4, 0.7):
        _register_number(allowed_nums, threshold)

    return Facts(
        engine_state=state,
        recent_trends=trends,
        shap_drivers=drivers,
        model_uncertainty=uncertainty,
        fact_items=fact_items,
        allowed_numbers=sorted(allowed_nums),
        trend_window=trend_window,
    )
