"""Provider-agnostic embedding interface.

Every persisted vector stores `model_name` and `dimension` alongside the vector
so mixed-model embeddings can never be silently compared.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Abstract base class for dense text embedding backends."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical identifier of the embedding model."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output vector dimensionality."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single retrieval query."""
