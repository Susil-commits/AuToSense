"""Tests for Sprint 4 RAG chunking, idempotency, license enforcement, and knowledge API."""

from __future__ import annotations

from collections.abc import Generator
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from rag.ingestor import chunk_words, clean_page_text
from rag.retriever import RetrievedChunk, _build_or_tsquery, _extract_query_terms, _fuse_rrf


def test_build_or_tsquery_strips_stopwords_and_uses_or() -> None:
    q = _build_or_tsquery("How does STAGNN apply operating condition clustering?")
    assert " | " in q
    assert "stagnn" in q
    assert "clustering" in q
    assert "how" not in q.split(" | ")
    assert "does" not in q.split(" | ")
    terms = _extract_query_terms("Why why is STAGNN used for clustering?")
    assert terms == ["stagnn", "clustering"]


def test_clean_and_chunk_words_with_overlap() -> None:
    raw = "turbofan  degrad-\nation\n\n\nremaining useful life " * 40
    cleaned = clean_page_text(raw)
    assert "degradation" in cleaned
    chunks = chunk_words(cleaned, chunk_size=50, overlap=10)
    assert len(chunks) >= 2
    # Overlap means trailing words of chunk 0 appear at start of chunk 1
    assert set(chunks[0].split()[-10:]).intersection(chunks[1].split()[:10])


def test_rrf_fusion_combines_vector_and_text_ranks() -> None:
    vec = [
        {"chunk_id": 1, "vector_score": 0.91, "text_score": None},
        {"chunk_id": 2, "vector_score": 0.85, "text_score": None},
    ]
    fts = [
        {"chunk_id": 2, "vector_score": None, "text_score": 0.72},
        {"chunk_id": 3, "vector_score": None, "text_score": 0.65},
    ]
    fused = _fuse_rrf(vec, fts, rrf_k=60)
    # Chunk 2 appears in BOTH lists -> should rank #1
    assert fused[0]["chunk_id"] == 2
    assert fused[0]["vector_score"] == 0.85
    assert fused[0]["text_score"] == 0.72


@pytest.fixture()
def knowledge_client() -> Generator[TestClient, None, None]:
    sample_hits = [
        RetrievedChunk(
            chunk_id=101 + i,
            document_id=1 + i,
            doc_key=f"arxiv_000{i}",
            document_title=f"Turbofan PHM Paper {i}",
            page=i + 1,
            chunk_index=0,
            source_url=f"https://arxiv.org/abs/000{i}",
            license="CC BY 4.0",
            chunk_text="HPC outlet temperature rises as compressor efficiency degrades.",
            vector_score=0.88 - i * 0.02,
            text_score=0.45 - i * 0.01,
            rrf_score=0.031 - i * 0.001,
            rerank_score=0.92 - i * 0.05,
            retrieval_stage="hybrid_rerank",
        )
        for i in range(5)
    ]
    with patch("api.routers.knowledge.retrieve", return_value=sample_hits):
        with TestClient(app) as tc:
            yield tc


def test_knowledge_search_returns_k_results_with_required_fields_and_license(
    knowledge_client: TestClient,
) -> None:
    resp = knowledge_client.get("/api/v1/knowledge/search", params={"q": "HPC degradation", "k": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 5
    required_fields = {
        "chunk_text",
        "document_title",
        "page",
        "source_url",
        "license",
        "vector_score",
        "text_score",
        "rerank_score",
        "retrieval_stage",
    }
    for item in body["results"]:
        assert required_fields.issubset(item.keys())
        assert item["license"] is not None and len(item["license"]) > 0
