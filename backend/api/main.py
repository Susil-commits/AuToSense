"""AutoSense AI FastAPI application entry point (v1)."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers.agent import router as agent_router
from api.routers.engines import router as engines_router
from api.routers.fleet import router as fleet_router
from api.routers.knowledge import router as knowledge_router
from api.schemas import HealthResponse

load_dotenv()


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


app = FastAPI(
    title="AutoSense AI API",
    version="0.1.0",
    description="Predictive-maintenance decision-support API for NASA C-MAPSS telemetry.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


app.include_router(engines_router, prefix="/api/v1")
app.include_router(fleet_router, prefix="/api/v1")
app.include_router(knowledge_router, prefix="/api/v1")
app.include_router(agent_router, prefix="/api/v1")
