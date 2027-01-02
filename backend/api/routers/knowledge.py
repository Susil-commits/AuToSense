"""Knowledge base search and document listing endpoints (/api/v1/knowledge/*)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.schemas import (
    KnowledgeDocumentsResponse,
    KnowledgeDocumentSummary,
    KnowledgeSearchResponse,
    KnowledgeSearchResult,
    RetrievalStage,
)
from db.session import get_db
from rag.retriever import retrieve

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@router.get("/documents", response_model=KnowledgeDocumentsResponse)
def list_knowledge_documents(db: Session = Depends(get_db)) -> KnowledgeDocumentsResponse:
    rows = (
        db.execute(
            text(
                """
            SELECT
                d.id,
                d.doc_key,
                d.title,
                d.source_url,
                d.license,
                d.page_count,
                d.date_retrieved,
                d.chunk_config,
                COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id ASC
            """
            )
        )
        .mappings()
        .all()
    )

    docs = [
        KnowledgeDocumentSummary(
            id=int(r["id"]),
            doc_key=r["doc_key"],
            title=r["title"],
            source_url=r["source_url"],
            license=r["license"],
            page_count=int(r["page_count"]),
            chunk_count=int(r["chunk_count"]),
            date_retrieved=r["date_retrieved"],
            chunk_config=r["chunk_config"],
        )
        for r in rows
    ]
    return KnowledgeDocumentsResponse(documents=docs, total=len(docs))


@router.get("/search", response_model=KnowledgeSearchResponse)
def search_knowledge(
    q: str = Query(..., min_length=2, description="Natural-language maintenance or PHM query"),
    k: int = Query(default=5, ge=1, le=20),
    mode: RetrievalStage = Query(default="hybrid_rerank"),
) -> KnowledgeSearchResponse:
    hits = retrieve(query=q, k=k, mode=mode)
    return KnowledgeSearchResponse(
        query=q,
        mode=mode,
        k=k,
        total_results=len(hits),
        results=[
            KnowledgeSearchResult(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                doc_key=h.doc_key,
                document_title=h.document_title,
                page=h.page,
                chunk_index=h.chunk_index,
                source_url=h.source_url,
                license=h.license,
                chunk_text=h.chunk_text,
                vector_score=h.vector_score,
                text_score=h.text_score,
                rrf_score=h.rrf_score,
                rerank_score=h.rerank_score,
                retrieval_stage=h.retrieval_stage,
            )
            for h in hits
        ],
    )
