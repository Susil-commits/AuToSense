"""Factory helper to instantiate the configured LLMProvider from environment variables."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from llm.base import LLMProvider
from llm.gemini import GeminiProvider
from llm.groq import GroqProvider

load_dotenv()


def get_llm_provider(provider_name: str | None = None) -> LLMProvider:
    """Return an LLMProvider instance selected via LLM_PROVIDER env var ('gemini' | 'groq')."""
    selected = (provider_name or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
    if selected == "gemini":
        return GeminiProvider()
    if selected == "groq":
        return GroqProvider()
    raise ValueError(f"Unsupported LLM_PROVIDER '{selected}'. Expected 'gemini' or 'groq'.")
