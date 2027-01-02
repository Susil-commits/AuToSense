"""API tests for /api/v1/agent/* and /engines/{id}/recommendations using FakeLLMProvider."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from tests.test_agent_graph import FakeLLMProvider


def test_agent_ask_endpoint_out_of_scope_refusal() -> None:
    fake = FakeLLMProvider(['{"intent": "out_of_scope"}'])
    with patch("api.routers.agent.get_llm_provider", return_value=fake):
        with TestClient(app) as tc:
            resp = tc.post(
                "/api/v1/agent/ask",
                json={"engine_id": "FD001-T020", "question": "What is the weather in Tokyo?"},
            )
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "out_of_scope"
    assert body["refused"] is True


def test_get_agent_run_404_on_missing() -> None:
    with patch("api.routers.agent._fetch_run_detail", return_value=None):
        with TestClient(app) as tc:
            resp = tc.get("/api/v1/agent/runs/run_doesnotexist")
    assert resp.status_code == 404


def test_submit_approval_conflict_when_not_awaiting() -> None:
    fake_detail = {"run": {"id": "run_1", "status": "completed", "provider": "groq"}}
    with patch("api.routers.agent._fetch_run_detail", return_value=fake_detail):
        with TestClient(app) as tc:
            resp = tc.post(
                "/api/v1/agent/runs/run_1/approval",
                json={"decision": "approve", "reviewer": "tester", "notes": "ok"},
            )
    assert resp.status_code == 409
