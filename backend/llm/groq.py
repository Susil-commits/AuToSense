"""Groq implementation of LLMProvider via Groq's OpenAI-compatible Chat Completions API."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from llm.base import LLMProvider, LLMResponse, ToolCall, ToolDefinition
from llm.retry import retry_with_backoff

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    """Groq backend configured strictly via environment variables."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        max_attempts: int = 4,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GROQ_API_KEY is required. Set it in your .env file or pass api_key explicitly."
            )
        resolved_model = model or os.getenv("GROQ_MODEL")
        if not resolved_model:
            raise ValueError(
                "GROQ_MODEL is required. Set it in your .env file or pass model explicitly."
            )

        self._api_key = resolved_key
        self._model = resolved_model
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._transport = transport

    @property
    def model(self) -> str:
        return self._model

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._build_messages(prompt, system_instruction),
            "temperature": temperature,
        }
        data = self._post(payload)
        return self._normalize_response(data)

    def tool_call(
        self,
        prompt: str,
        tools: list[ToolDefinition],
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": self._build_messages(prompt, system_instruction),
            "temperature": temperature,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters_schema,
                    },
                }
                for t in tools
            ],
            "tool_choice": "auto",
        }
        data = self._post(payload)
        return self._normalize_response(data)

    def _build_messages(self, prompt: str, system_instruction: str | None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        def _do_request() -> dict[str, Any]:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.post(GROQ_CHAT_COMPLETIONS_URL, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()  # type: ignore[no-any-return]

        return retry_with_backoff(_do_request, max_attempts=self._max_attempts)

    def _normalize_response(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        text = message.get("content") or ""

        tool_calls: list[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {}
            tool_calls.append(ToolCall(name=fn.get("name", ""), arguments=parsed_args))

        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=data.get("model", self._model),
            tool_calls=tool_calls,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            raw=data,
        )
