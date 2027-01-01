"""Unit tests for LLMProvider implementations and factory (no live network calls)."""

from __future__ import annotations

import pytest

from llm import GeminiProvider, GroqProvider, ToolDefinition, get_llm_provider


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
