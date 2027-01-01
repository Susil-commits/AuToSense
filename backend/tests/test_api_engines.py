"""API tests for FastAPI v1 engine and telemetry endpoints."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from db.models import Base, Engine, SensorReading
from db.session import get_db


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    with TestingSessionLocal() as db:
        db.add_all(
            [
                Engine(
                    id="FD001-U001",
                    dataset="FD001",
                    split="train",
                    unit_id=1,
                    status="unscored",
                    last_cycle=3,
                ),
                Engine(
                    id="FD001-T001",
                    dataset="FD001",
                    split="test",
                    unit_id=1,
                    status="unscored",
                    last_cycle=2,
                ),
            ]
        )
        db.add_all(
            [
                SensorReading(
                    engine_id="FD001-U001", cycle=1, op1=0.001, op2=0.0001, s2=641.8, s4=1400.6
                ),
                SensorReading(
                    engine_id="FD001-U001", cycle=2, op1=0.002, op2=0.0002, s2=642.1, s4=1403.1
                ),
                SensorReading(
                    engine_id="FD001-U001", cycle=3, op1=0.003, op2=0.0003, s2=642.4, s4=1405.8
                ),
                SensorReading(
                    engine_id="FD001-T001", cycle=1, op1=0.000, op2=0.0000, s2=642.0, s4=1398.2
                ),
                SensorReading(
                    engine_id="FD001-T001", cycle=2, op1=-0.001, op2=0.0001, s2=642.3, s4=1399.9
                ),
            ]
        )
        db.commit()

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_list_engines_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/engines")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert body["counts_by_status"]["unscored"] == 2
    assert [e["id"] for e in body["engines"]] == ["FD001-T001", "FD001-U001"]

    filtered = client.get("/api/v1/engines", params={"split": "train"})
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["engines"][0]["id"] == "FD001-U001"


def test_get_engine_detail_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/engines/FD001-U001")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == "FD001-U001"
    assert body["reading_count"] == 3
    assert body["last_cycle"] == 3
    assert body["active_sensors"] == ["s2", "s4"]

    missing = client.get("/api/v1/engines/FD001-U999")
    assert missing.status_code == 404


def test_get_engine_telemetry_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/engines/FD001-U001/telemetry", params={"sensors": "s2"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["engine_id"] == "FD001-U001"
    assert body["total_points"] == 3
    assert body["available_sensors"] == ["s2", "s4"]
    assert [r["cycle"] for r in body["readings"]] == [1, 2, 3]
    assert list(body["readings"][0]["sensors"].keys()) == ["s2"]

    bad_sensor = client.get("/api/v1/engines/FD001-U001/telemetry", params={"sensors": "s99"})
    assert bad_sensor.status_code == 422

    missing = client.get("/api/v1/engines/FD001-U999/telemetry")
    assert missing.status_code == 404
