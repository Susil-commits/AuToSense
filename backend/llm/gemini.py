"""Google Gemini implementation of LLMProvider via the google-genai SDK."""

from __future__ import annotations

import os
from typing import Any

from google import genai
from google.genai import types

from llm.base import LLMProvider, LLMResponse, ToolCall, ToolDefinition
from llm.retry import retry_with_backoff


class GeminiProvider(LLMProvider):
    """Gemini backend configured strictly via environment variables."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_attempts: int = 4,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in your .env file or pass api_key explicitly."
            )
        resolved_model = model or os.getenv("GEMINI_MODEL")
        if not resolved_model:
            raise ValueError(
                "GEMINI_MODEL is required. Set it in your .env file or pass model explicitly."
            )

        self._model = resolved_model
        self._max_attempts = max_attempts
        self._client = genai.Client(api_key=resolved_key)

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
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
        )
        response = retry_with_backoff(
            lambda: self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            ),
            max_attempts=self._max_attempts,
        )
        return self._normalize_response(response)

    def tool_call(
        self,
        prompt: str,
        tools: list[ToolDefinition],
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters=t.parameters_schema,
            )
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            tools=[types.Tool(function_declarations=declarations)],
        )
        response = retry_with_backoff(
            lambda: self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=config,
            ),
            max_attempts=self._max_attempts,
        )
        return self._normalize_response(response)

    def _normalize_response(self, response: Any) -> LLMResponse:
        tool_calls: list[ToolCall] = []
        function_calls = getattr(response, "function_calls", None) or []
        for fc in function_calls:
            tool_calls.append(
                ToolCall(
                    name=fc.name,
                    arguments=dict(fc.args) if getattr(fc, "args", None) else {},
                )
            )

        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = getattr(usage, "candidates_token_count", None) if usage else None
        text = getattr(response, "text", None) or ""

        return LLMResponse(
            text=text,
            model=self._model,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw=response,
        )
