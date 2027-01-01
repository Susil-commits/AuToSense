"""Tests for Sprint 2 ML helpers, health index, scoring idempotency, and new API endpoints."""

from __future__ import annotations

from collections.abc import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from api.main import app
from db.models import Base, Engine, EngineExplanation, Prediction, SensorReading
from db.session import get_db
from ml.health_index import (
    classify_engine_status,
    compute_health_index,
    normalize_anomaly_score,
)
from ml.metrics import clip_rul_predictions, is_rul_capped, mae, nasa_asymmetric_score, rmse


def test_metrics_and_rul_clipping_sanity() -> None:
    y_true = np.array([50.0, 100.0])
    y_early = np.array([40.0, 90.0])
    y_late = np.array([60.0, 110.0])

    assert rmse(y_true, y_early) == pytest.approx(10.0)
    assert mae(y_true, y_early) == pytest.approx(10.0)
    # NASA score penalizes late predictions (overestimating RUL) more heavily than early ones
    assert nasa_asymmetric_score(y_true, y_late) > nasa_asymmetric_score(y_true, y_early)

    clipped = clip_rul_predictions(np.array([-12.5, 40.0, 148.2]), rul_clip=125.0)
    assert clipped.min() >= 0.0
    assert clipped.max() <= 125.0
    assert list(clipped) == [0.0, 40.0, 125.0]
    assert is_rul_capped(125.0, rul_clip=125.0) is True
    assert is_rul_capped(124.9, rul_clip=125.0) is True
    assert is_rul_capped(80.0, rul_clip=125.0) is False


def test_health_index_and_rule_based_status() -> None:
    # Exact formula check: 100 * (0.70 * (rul/125) + 0.30 * (1 - anomaly))
    assert compute_health_index(125.0, 0.0, 125.0) == 100.0
    assert compute_health_index(0.0, 1.0, 125.0) == 0.0
    assert compute_health_index(62.5, 0.5, 125.0) == pytest.approx(50.0)
    # Out-of-range inputs are clipped safely into [0, 100]
    assert 0.0 <= compute_health_index(-5.0, 1.5, 125.0) <= 100.0
    assert 0.0 <= compute_health_index(200.0, -0.2, 125.0) <= 100.0

    # Monotonic anomaly normalization bounded in [0, 1]
    assert normalize_anomaly_score(0.0, 0.1, 0.5) == 0.0
    assert normalize_anomaly_score(0.9, 0.1, 0.5) == 1.0
    assert normalize_anomaly_score(0.3, 0.1, 0.5) == pytest.approx(0.5)

    # Rule-based status thresholds
    assert classify_engine_status(predicted_rul=20.0, health_index=60.0) == "critical"
    assert classify_engine_status(predicted_rul=50.0, health_index=35.0) == "critical"
    assert classify_engine_status(predicted_rul=60.0, health_index=75.0) == "warning"
    assert classify_engine_status(predicted_rul=100.0, health_index=65.0) == "warning"
    assert classify_engine_status(predicted_rul=110.0, health_index=88.0) == "healthy"


@pytest.fixture()
def sprint2_client() -> Generator[tuple[TestClient, sessionmaker[Session]], None, None]:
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
                    id="FD001-T001",
                    dataset="FD001",
                    split="test",
                    unit_id=1,
                    status="healthy",
                    last_cycle=31,
                ),
                Engine(
                    id="FD001-T002",
                    dataset="FD001",
                    split="test",
                    unit_id=2,
                    status="critical",
                    last_cycle=190,
                ),
                Engine(
                    id="FD001-U001",
                    dataset="FD001",
                    split="train",
                    unit_id=1,
                    status="unscored",
                    last_cycle=192,
                ),
            ]
        )
        db.add(SensorReading(engine_id="FD001-T001", cycle=31, s2=642.1, s4=1400.2))
        db.add_all(
            [
                Prediction(
                    engine_id="FD001-T001",
                    cycle=31,
                    predicted_rul=125.0,
                    is_rul_capped=True,
                    anomaly_score=0.05,
                    health_index=98.5,
                    model_version="test-v1",
                ),
                Prediction(
                    engine_id="FD001-T002",
                    cycle=190,
                    predicted_rul=14.2,
                    is_rul_capped=False,
                    anomaly_score=0.91,
                    health_index=10.65,
                    model_version="test-v1",
                ),
                EngineExplanation(
                    engine_id="FD001-T002",
                    cycle=190,
                    model_version="test-v1",
                    base_value=82.5,
                    top_features=[
                        {
                            "feature": "s11_roll_mean",
                            "shap_value": -28.4,
                            "feature_value": 48.12,
                            "direction": "risk_increasing",
                        },
                        {
                            "feature": "s4_roll_mean",
                            "shap_value": -19.2,
                            "feature_value": 1425.3,
                            "direction": "risk_increasing",
                        },
                    ],
                    caption=(
                        "s11_roll_mean and s4_roll_mean are the largest contributors "
                        "to this 14.2-cycle RUL estimate."
                    ),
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
        yield tc, TestingSessionLocal
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)


def test_fleet_summary_endpoint(sprint2_client) -> None:
    tc, _ = sprint2_client
    resp = tc.get("/api/v1/fleet/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert body["scored"] == 2
    assert body["healthy"] == 1
    assert body["critical"] == 1
    assert body["unscored"] == 1
    assert body["capped_rul_count"] == 1

    test_only = tc.get("/api/v1/fleet/summary", params={"split": "test"})
    assert test_only.status_code == 200
    assert test_only.json()["total"] == 2
    assert test_only.json()["unscored"] == 0


def test_engine_prediction_endpoint(sprint2_client) -> None:
    tc, _ = sprint2_client
    capped = tc.get("/api/v1/engines/FD001-T001/prediction")
    assert capped.status_code == 200
    assert capped.json()["is_rul_capped"] is True
    assert capped.json()["rul_display"] == "125+"
    assert 0.0 <= capped.json()["health_index"] <= 100.0

    normal = tc.get("/api/v1/engines/FD001-T002/prediction")
    assert normal.status_code == 200
    assert normal.json()["is_rul_capped"] is False
    assert normal.json()["rul_display"] == "14.2"

    unscored = tc.get("/api/v1/engines/FD001-U001/prediction")
    assert unscored.status_code == 404


def test_engine_explanation_endpoint(sprint2_client) -> None:
    tc, _ = sprint2_client
    resp = tc.get("/api/v1/engines/FD001-T002/explanation")
    assert resp.status_code == 200
    body = resp.json()
    assert body["engine_id"] == "FD001-T002"
    assert len(body["top_features"]) == 2
    assert body["top_features"][0]["feature"] == "s11_roll_mean"
    assert "s11_roll_mean" in body["caption"]

    missing = tc.get("/api/v1/engines/FD001-U001/explanation")
    assert missing.status_code == 404


def test_prediction_uniqueness_constraint_enforces_idempotency(sprint2_client) -> None:
    from sqlalchemy.exc import IntegrityError

    _, session_factory = sprint2_client
    with session_factory() as db:
        before = db.scalar(select(func.count(Prediction.id)))
        db.add(
            Prediction(
                engine_id="FD001-T001",
                cycle=31,
                predicted_rul=125.0,
                is_rul_capped=True,
                anomaly_score=0.05,
                health_index=98.5,
                model_version="test-v1",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
        after = db.scalar(select(func.count(Prediction.id)))
        assert before == after
