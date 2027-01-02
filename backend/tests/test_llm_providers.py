"""Unit tests for LLMProvider implementations, retry/backoff, and factory (no network)."""

from __future__ import annotations

import httpx
import pytest

from llm import GeminiProvider, GroqProvider, ToolDefinition, get_llm_provider
from llm.retry import retry_with_backoff


def test_providers_require_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider()
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqProvider()


def test_factory_selects_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-key")
    monkeypatch.setenv("GROQ_MODEL", "dummy-model")
    provider = get_llm_provider()
    assert isinstance(provider, GroqProvider)
    assert provider.model == "dummy-model"

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        get_llm_provider("unknown")


def test_groq_normalizes_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = GroqProvider(api_key="dummy-key", model="dummy-model")

    def fake_post(payload: dict) -> dict:
        assert payload["tools"][0]["function"]["name"] == "get_engine_prediction"
        return {
            "model": "dummy-model",
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "get_engine_prediction",
                                    "arguments": '{"engine_id": "FD001-T020"}',
                                }
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8},
        }

    monkeypatch.setattr(provider, "_post", fake_post)
    resp = provider.tool_call(
        "Check FD001-T020",
        [
            ToolDefinition(
                name="get_engine_prediction",
                description="Fetch stored RUL prediction",
                parameters_schema={
                    "type": "object",
                    "properties": {"engine_id": {"type": "string"}},
                    "required": ["engine_id"],
                },
            )
        ],
    )
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_engine_prediction"
    assert resp.tool_calls[0].arguments == {"engine_id": "FD001-T020"}
    assert resp.input_tokens == 12
    assert resp.output_tokens == 8


def test_groq_retries_429_and_503_honoring_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    recorded_sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2.5"}, request=request)
        if calls == 2:
            return httpx.Response(503, request=request)
        return httpx.Response(
            200,
            json={
                "model": "dummy-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
            request=request,
        )

    import llm.retry as retry_mod

    monkeypatch.setattr(retry_mod.time, "sleep", lambda s: recorded_sleeps.append(s))
    transport = httpx.MockTransport(handler)
    provider = GroqProvider(api_key="dummy", model="dummy-model", transport=transport)
    resp = provider.generate("ping")

    assert resp.text == "ok"
    assert calls == 3
    assert recorded_sleeps[0] == pytest.approx(2.5)
    assert recorded_sleeps[1] >= 1.0  # exponential backoff attempt 2


def test_retry_helper_does_not_retry_400() -> None:
    calls = 0

    def fail_400() -> None:
        nonlocal calls
        calls += 1
        req = httpx.Request("POST", "https://example.com")
        raise httpx.HTTPStatusError("bad request", request=req, response=httpx.Response(400))

    with pytest.raises(httpx.HTTPStatusError):
        retry_with_backoff(fail_400, sleep_fn=lambda _: None)
    assert calls == 1
