"""Provider-agnostic LLM interface.

Hard rule: ML predicts, DB stores facts, LLM only explains. Any numbers cited
by an LLM response must come from explicit tool calls passed through this
interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolDefinition:
    """Declarative specification for a callable tool exposed to an LLM."""

    name: str
    description: str
    parameters_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """Structured tool invocation emitted by an LLM provider."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by any LLM provider implementation."""

    text: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: Any = None


class LLMProvider(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Generate a text completion for the given prompt."""

    @abstractmethod
    def tool_call(
        self,
        prompt: str,
        tools: list[ToolDefinition],
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Invoke the model with tool definitions and return any tool calls."""
