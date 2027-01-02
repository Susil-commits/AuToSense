"""LangGraph Decision Agent REST + SSE endpoints (/api/v1/agent/*)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import text

from agent.graph import (
    build_agent_graph,
    ensure_agent_tables,
    new_run_id,
    open_postgres_checkpointer,
    resume_approval_command,
)
from agent.router import ask_engine_question
from agent.schemas import ApprovalPayload, AskResponse
from db.session import engine as db_engine
from llm.factory import get_llm_provider

router = APIRouter(tags=["agent"])


class InvestigateRequest(BaseModel):
    engine_id: str = Field(..., min_length=1, max_length=32)
    provider: str | None = Field(default=None, pattern="^(gemini|groq)$")


class AskRequest(BaseModel):
    engine_id: str = Field(..., min_length=1, max_length=32)
    question: str = Field(..., min_length=2, max_length=1000)
    provider: str | None = Field(default=None, pattern="^(gemini|groq)$")


def _sse_event(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"


def _resolve_provider_name(explicit: str | None) -> str:
    return (explicit or os.getenv("LLM_PROVIDER", "groq")).strip().lower()


def _fetch_run_detail(run_id: str) -> dict[str, Any] | None:
    ensure_agent_tables()
    with db_engine.connect() as conn:
        run_row = (
            conn.execute(
                text("SELECT * FROM agent_runs WHERE id = :rid"),
                {"rid": run_id},
            )
            .mappings()
            .first()
        )
        if not run_row:
            return None
        step_rows = (
            conn.execute(
                text("SELECT * FROM agent_steps WHERE run_id = :rid ORDER BY id ASC"),
                {"rid": run_id},
            )
            .mappings()
            .all()
        )
        rec_row = (
            conn.execute(
                text("SELECT * FROM recommendations WHERE run_id = :rid"),
                {"rid": run_id},
            )
            .mappings()
            .first()
        )

    return {
        "run": {
            "id": run_row["id"],
            "engine_id": run_row["engine_id"],
            "status": run_row["status"],
            "provider": run_row["provider"],
            "model": run_row["model"],
            "error_message": run_row["error_message"],
            "created_at": run_row["created_at"].isoformat() if run_row["created_at"] else None,
            "updated_at": run_row["updated_at"].isoformat() if run_row["updated_at"] else None,
        },
        "steps": [
            {
                "node": s["node"],
                "status": s["status"],
                "input_summary": s["input_summary"],
                "output_summary": s["output_summary"],
                "latency_ms": s["latency_ms"],
                "tokens_in": s["tokens_in"],
                "tokens_out": s["tokens_out"],
                "metadata": s["metadata"],
            }
            for s in step_rows
        ],
        "recommendation": _serialize_rec(rec_row) if rec_row else None,
    }


def _serialize_rec(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "run_id": row["run_id"],
        "engine_id": row["engine_id"],
        "tier": row["tier"],
        "triggered_rules": row["triggered_rules"],
        "rule_strength": row["rule_strength"],
        "explanation": row["explanation"],
        "validation": row["validation"],
        "research_context": row["research_context"],
        "approval_status": row["approval_status"],
        "reviewer": row["reviewer"],
        "review_notes": row["review_notes"],
        "reviewed_at": row["reviewed_at"].isoformat() if row["reviewed_at"] else None,
        "provider": row["provider"],
        "model": row["model"],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
    }


@router.post("/agent/investigate")
def investigate_engine_sse(req: InvestigateRequest) -> StreamingResponse:
    """Start a checkpointed LangGraph run and stream step events over SSE."""
    run_id = new_run_id()
    provider_name = _resolve_provider_name(req.provider)

    def event_stream() -> Iterator[str]:
        yield _sse_event(
            "run_started",
            {"run_id": run_id, "engine_id": req.engine_id, "provider": provider_name},
        )
        try:
            llm = get_llm_provider(provider_name)
            with open_postgres_checkpointer() as saver:
                graph = build_agent_graph(
                    llm=llm,
                    provider_name=provider_name,
                    checkpointer=saver,
                    persist_db=True,
                )
                cfg = {"configurable": {"thread_id": run_id}}
                init_state = {
                    "run_id": run_id,
                    "engine_id": req.engine_id,
                    "provider_name": provider_name,
                    "model_name": getattr(llm, "model", ""),
                }

                paused = False
                for event in graph.stream(init_state, config=cfg, stream_mode="updates"):
                    for node_name, update in event.items():
                        if node_name == "__interrupt__":
                            paused = True
                            yield _sse_event(
                                "awaiting_approval",
                                {
                                    "run_id": run_id,
                                    "engine_id": req.engine_id,
                                    "status": "awaiting_approval",
                                },
                            )
                            continue
                        step_list = update.get("steps") if isinstance(update, dict) else None
                        latest_step = step_list[-1] if step_list else None
                        yield _sse_event(
                            "node_end",
                            {
                                "run_id": run_id,
                                "node": node_name,
                                "step": latest_step,
                            },
                        )

                detail = _fetch_run_detail(run_id)
                yield _sse_event(
                    "complete",
                    {
                        "run_id": run_id,
                        "status": "awaiting_approval"
                        if paused
                        else (detail["run"]["status"] if detail else "completed"),
                        "detail": detail,
                    },
                )
        except Exception as exc:  # noqa: BLE001
            yield _sse_event(
                "error",
                {"run_id": run_id, "engine_id": req.engine_id, "message": str(exc)},
            )

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/agent/runs/{run_id}/approval")
def submit_approval(run_id: str, payload: ApprovalPayload) -> dict[str, Any]:
    """Resume an interrupted LangGraph run with approve / reject / edit(notes)."""
    existing = _fetch_run_detail(run_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Agent run '{run_id}' not found")
    if existing["run"]["status"] != "awaiting_approval":
        st = existing["run"]["status"]
        raise HTTPException(
            status_code=409,
            detail=f"Run '{run_id}' is '{st}', not awaiting_approval",
        )

    provider_name = existing["run"]["provider"] or _resolve_provider_name(None)
    llm = get_llm_provider(provider_name)
    with open_postgres_checkpointer() as saver:
        graph = build_agent_graph(
            llm=llm,
            provider_name=provider_name,
            checkpointer=saver,
            persist_db=True,
        )
        cfg = {"configurable": {"thread_id": run_id}}
        graph.invoke(
            resume_approval_command(payload.decision, payload.reviewer, payload.notes),
            config=cfg,
        )

    updated = _fetch_run_detail(run_id)
    if updated is None:
        raise HTTPException(status_code=500, detail="Run vanished after resume")
    return updated


@router.get("/agent/runs/{run_id}")
def get_agent_run(run_id: str) -> dict[str, Any]:
    detail = _fetch_run_detail(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Agent run '{run_id}' not found")
    return detail


@router.get("/engines/{engine_id}/recommendations")
def list_engine_recommendations(engine_id: str) -> dict[str, Any]:
    ensure_agent_tables()
    with db_engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    "SELECT * FROM recommendations WHERE engine_id = :eid ORDER BY created_at DESC"
                ),
                {"eid": engine_id},
            )
            .mappings()
            .all()
        )
    recs = [_serialize_rec(r) for r in rows]
    return {"engine_id": engine_id, "total": len(recs), "recommendations": recs}


@router.post("/agent/ask", response_model=AskResponse)
def ask_agent(req: AskRequest) -> AskResponse:
    provider_name = _resolve_provider_name(req.provider)
    llm = get_llm_provider(provider_name)
    return ask_engine_question(
        engine_id=req.engine_id,
        question=req.question,
        llm=llm,
        provider_name=provider_name,
    )
