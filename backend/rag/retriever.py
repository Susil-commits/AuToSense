"""Hybrid RAG retrieval (pgvector cosine + Postgres FTS + RRF) with cross-encoder reranking.

No LLM is involved at this stage. Exposes `retrieve(query, k=5, mode="hybrid_rerank")`.

FTS strategy (AND-first with coverage-weighted OR fallback):
1. First try strict `websearch_to_tsquery('english', q)` (AND over all non-stopword terms)
   for high-precision exact matches.
2. Backfill remaining slots with an OR-based `to_tsquery` over non-stopword query terms,
   ranked by distinct matched query terms + length-normalized `ts_rank(..., 32)` and a
   lightweight document-title lexeme boost.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

from sentence_transformers import CrossEncoder
from sqlalchemy import text

from db.session import engine
from embeddings.base import EmbeddingProvider
from embeddings.local_bge import LocalBGEEmbeddingProvider

RetrievalMode = Literal["vector", "text", "hybrid_rrf", "hybrid_rerank"]
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_CANDIDATE_POOL = 20
RRF_K = 60

_FTS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "used",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "why",
        "with",
        "over",
        "between",
        "through",
        "than",
        "also",
        "can",
        "could",
        "each",
        "many",
        "much",
        "more",
        "most",
        "such",
        "their",
        "there",
        "these",
        "those",
        "will",
        "would",
        "about",
        "after",
        "before",
        "during",
        "only",
        "same",
        "they",
        "them",
        "then",
        "very",
    }
)


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    doc_key: str
    document_title: str
    page: int
    chunk_index: int
    source_url: str
    license: str
    chunk_text: str
    vector_score: float | None
    text_score: float | None
    rrf_score: float | None
    rerank_score: float | None
    retrieval_stage: str


_EMBEDDER_CACHE: EmbeddingProvider | None = None
_RERANKER_CACHE: CrossEncoder | None = None


def get_embedder() -> EmbeddingProvider:
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is None:
        _EMBEDDER_CACHE = LocalBGEEmbeddingProvider()
    return _EMBEDDER_CACHE


def get_reranker() -> CrossEncoder:
    global _RERANKER_CACHE
    if _RERANKER_CACHE is None:
        model_name = os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        _RERANKER_CACHE = CrossEncoder(model_name)
    return _RERANKER_CACHE


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _extract_query_terms(query: str, max_terms: int = 20) -> list[str]:
    """Extract deduplicated alphanumeric query terms minus common English stopwords."""
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", query)]
    terms = [t for t in dict.fromkeys(tokens) if t not in _FTS_STOPWORDS]
    return (terms or tokens)[:max_terms]


def _build_or_tsquery(query: str) -> str:
    """Convert a natural-language question into an OR-combined Postgres tsquery."""
    return " | ".join(_extract_query_terms(query))


def _search_vector(query_vec: list[float], limit: int) -> list[dict]:
    sql = text(
        """
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.doc_key,
            d.title AS document_title,
            c.page,
            c.chunk_index,
            d.source_url,
            d.license,
            c.text AS chunk_text,
            (1.0 - (c.embedding <=> CAST(:qvec AS vector))) AS vector_score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        ORDER BY c.embedding <=> CAST(:qvec AS vector) ASC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, {"qvec": _vec_literal(query_vec), "limit": limit}).mappings().all()
    return [dict(r) for r in rows]


def _search_fts(query: str, limit: int) -> list[dict]:
    """AND-first Postgres FTS with coverage-weighted, length-normalized OR fallback."""
    terms = _extract_query_terms(query)
    if not terms:
        return []
    or_query = " | ".join(terms)

    # Dynamic safe parameter binding for distinct-term coverage in chunk text + title
    params: dict[str, object] = {"raw_q": query, "or_q": or_query, "limit": limit}
    term_hits_sql: list[str] = []
    title_hits_sql: list[str] = []
    for idx, term in enumerate(terms):
        key = f"t{idx}"
        params[key] = term
        term_hits_sql.append(
            f"(CASE WHEN c.search_tsv @@ to_tsquery('english', :{key}) THEN 1.0 ELSE 0.0 END)"
        )
        title_hits_sql.append(
            "(CASE WHEN to_tsvector('english', d.title) "
            f"@@ to_tsquery('english', :{key}) THEN 1.0 ELSE 0.0 END)"
        )

    coverage_expr = "(" + " + ".join(term_hits_sql) + f") / {float(len(terms)):.1f}"
    title_cov_expr = "(" + " + ".join(title_hits_sql) + f") / {float(len(terms)):.1f}"

    sql = text(
        f"""
        WITH ranked AS (
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.doc_key,
                d.title AS document_title,
                c.page,
                c.chunk_index,
                d.source_url,
                d.license,
                c.text AS chunk_text,
                (c.search_tsv @@ websearch_to_tsquery('english', :raw_q)) AS exact_and_match,
                (
                    1.5 * ({coverage_expr})
                    + 0.6 * ({title_cov_expr})
                    + ts_rank(c.search_tsv, to_tsquery('english', :or_q), 32)
                    + CASE WHEN c.search_tsv @@ websearch_to_tsquery('english', :raw_q)
                           THEN 1.0 ELSE 0.0 END
                ) AS text_score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.search_tsv @@ to_tsquery('english', :or_q)
        )
        SELECT
            chunk_id,
            document_id,
            doc_key,
            document_title,
            page,
            chunk_index,
            source_url,
            license,
            chunk_text,
            text_score
        FROM ranked
        ORDER BY exact_and_match DESC, text_score DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
    return [dict(r) for r in rows]


def _fuse_rrf(
    vec_rows: list[dict],
    fts_rows: list[dict],
    rrf_k: int = RRF_K,
) -> list[dict]:
    merged: dict[int, dict] = {}

    for rank, row in enumerate(vec_rows, start=1):
        cid = int(row["chunk_id"])
        entry = merged.setdefault(
            cid,
            {
                **row,
                "vector_score": None,
                "text_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["vector_score"] = round(float(row["vector_score"]), 5)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, row in enumerate(fts_rows, start=1):
        cid = int(row["chunk_id"])
        entry = merged.setdefault(
            cid,
            {
                **row,
                "vector_score": None,
                "text_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["text_score"] = round(float(row["text_score"]), 5)
        entry["rrf_score"] += 1.0 / (rrf_k + rank)

    fused = sorted(merged.values(), key=lambda r: r["rrf_score"], reverse=True)
    for item in fused:
        item["rrf_score"] = round(float(item["rrf_score"]), 6)
    return fused


def retrieve(
    query: str,
    k: int = 5,
    mode: RetrievalMode = "hybrid_rerank",
    candidate_pool: int = DEFAULT_CANDIDATE_POOL,
    embedder: EmbeddingProvider | None = None,
    reranker: CrossEncoder | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks using the requested retrieval stage."""
    clean_q = query.strip()
    if not clean_q:
        return []

    if mode == "text":
        rows = _search_fts(clean_q, k)
        return [
            RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                document_id=int(r["document_id"]),
                doc_key=r["doc_key"],
                document_title=r["document_title"],
                page=int(r["page"]),
                chunk_index=int(r["chunk_index"]),
                source_url=r["source_url"],
                license=r["license"],
                chunk_text=r["chunk_text"],
                vector_score=None,
                text_score=round(float(r["text_score"]), 5),
                rrf_score=None,
                rerank_score=None,
                retrieval_stage="text",
            )
            for r in rows
        ]

    emb = embedder or get_embedder()
    q_vec = emb.embed_query(clean_q)

    if mode == "vector":
        rows = _search_vector(q_vec, k)
        return [
            RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                document_id=int(r["document_id"]),
                doc_key=r["doc_key"],
                document_title=r["document_title"],
                page=int(r["page"]),
                chunk_index=int(r["chunk_index"]),
                source_url=r["source_url"],
                license=r["license"],
                chunk_text=r["chunk_text"],
                vector_score=round(float(r["vector_score"]), 5),
                text_score=None,
                rrf_score=None,
                rerank_score=None,
                retrieval_stage="vector",
            )
            for r in rows
        ]

    pool = max(k, candidate_pool)
    vec_rows = _search_vector(q_vec, pool)
    fts_rows = _search_fts(clean_q, pool)
    fused = _fuse_rrf(vec_rows, fts_rows)

    if mode == "hybrid_rrf":
        return [
            RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                document_id=int(r["document_id"]),
                doc_key=r["doc_key"],
                document_title=r["document_title"],
                page=int(r["page"]),
                chunk_index=int(r["chunk_index"]),
                source_url=r["source_url"],
                license=r["license"],
                chunk_text=r["chunk_text"],
                vector_score=r["vector_score"],
                text_score=r["text_score"],
                rrf_score=r["rrf_score"],
                rerank_score=None,
                retrieval_stage="hybrid_rrf",
            )
            for r in fused[:k]
        ]

    # hybrid_rerank: cross-encoder rerank top `pool` fused candidates
    candidates = fused[:pool]
    if not candidates:
        return []
    ce = reranker or get_reranker()
    pairs = [(clean_q, c["chunk_text"]) for c in candidates]
    scores = ce.predict(pairs, show_progress_bar=False)
    for cand, sc in zip(candidates, scores, strict=True):
        cand["rerank_score"] = round(float(sc), 5)

    reranked = sorted(candidates, key=lambda r: r["rerank_score"], reverse=True)[:k]
    return [
        RetrievedChunk(
            chunk_id=int(r["chunk_id"]),
            document_id=int(r["document_id"]),
            doc_key=r["doc_key"],
            document_title=r["document_title"],
            page=int(r["page"]),
            chunk_index=int(r["chunk_index"]),
            source_url=r["source_url"],
            license=r["license"],
            chunk_text=r["chunk_text"],
            vector_score=r["vector_score"],
            text_score=r["text_score"],
            rrf_score=r["rrf_score"],
            rerank_score=r["rerank_score"],
            retrieval_stage="hybrid_rerank",
        )
        for r in reranked
    ]
