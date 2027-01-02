"""Local reproducible sentence-transformers embedding provider (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

import os

from sentence_transformers import SentenceTransformer

from embeddings.base import EmbeddingProvider

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIM = 384
# Official BGE retrieval instruction prefix improves query->passage alignment
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class LocalBGEEmbeddingProvider(EmbeddingProvider):
    """CPU-friendly local BGE embeddings requiring no API key."""

    def __init__(self, model_name: str | None = None, batch_size: int = 32) -> None:
        self._model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self._batch_size = batch_size
        self._model = SentenceTransformer(self._model_name)
        self._dimension = int(self._model.get_sentence_embedding_dimension())

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, query: str) -> list[float]:
        prefixed = f"{BGE_QUERY_PREFIX}{query}" if "bge-" in self._model_name.lower() else query
        vec = self._model.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vec.tolist()
