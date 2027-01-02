"""Idempotent PDF ingestion pipeline: parse (preserving page numbers), clean, chunk, embed, load.

Guarantees:
- Only ingests documents listed in the verified `manifest.json` (license NEVER null).
- Computes SHA-256 `content_hash` per PDF; re-running with the same hash and chunk_config
  is a no-op (zero duplicate rows).
- Stores `embedding_model` and `embedding_dim` alongside every vector in `chunks`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sqlalchemy import text

from db.session import engine
from embeddings.base import EmbeddingProvider
from embeddings.local_bge import LocalBGEEmbeddingProvider
from etl.config import REPO_ROOT

RAW_KNOWLEDGE_DIR = REPO_ROOT / "data" / "knowledge" / "raw"
MANIFEST_PATH = RAW_KNOWLEDGE_DIR / "manifest.json"

# Default chunking locked on 20-question tuning split (D-024): ~780 tokens, ~115 overlap tokens
DEFAULT_CHUNK_WORDS = 600
DEFAULT_OVERLAP_WORDS = 90


def clean_page_text(raw: str) -> str:
    """Normalize whitespace, de-hyphenate line wraps, and strip non-printable chars."""
    txt = raw.replace("\x00", " ").replace("\r", "\n")
    txt = re.sub(r"-\s*\n\s*", "", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


def chunk_words(text_content: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping word-window chunks."""
    words = text_content.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if len(piece) < 30 and chunks:
            # Merge trailing tiny fragment into the previous chunk
            chunks[-1] = f"{chunks[-1]} {' '.join(piece)}"
            break
        chunks.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return chunks


def extract_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
) -> tuple[int, list[dict[str, Any]]]:
    """Return (page_count, list of {page, chunk_index, text}) preserving 1-based page numbers."""
    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    rows: list[dict[str, Any]] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            raw_text = ""
        cleaned = clean_page_text(raw_text)
        if len(cleaned) < 60:
            continue
        for c_idx, chunk_text in enumerate(chunk_words(cleaned, chunk_size, overlap)):
            rows.append({"page": page_idx, "chunk_index": c_idx, "text": chunk_text})

    return page_count, rows


def ensure_rag_schema() -> None:
    """Create documents and chunks tables + HNSW/GIN indexes idempotently on Postgres."""
    ddl = """
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS documents (
        id             BIGSERIAL PRIMARY KEY,
        doc_key        VARCHAR(64) NOT NULL UNIQUE,
        title          TEXT NOT NULL,
        source_url     TEXT NOT NULL,
        license        VARCHAR(120) NOT NULL,
        content_hash   VARCHAR(64) NOT NULL,
        page_count     INT NOT NULL CHECK (page_count >= 1),
        date_retrieved VARCHAR(20) NOT NULL,
        chunk_config   VARCHAR(64) NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
    );

    CREATE TABLE IF NOT EXISTS chunks (
        id              BIGSERIAL PRIMARY KEY,
        document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page            INT NOT NULL CHECK (page >= 1),
        chunk_index     INT NOT NULL CHECK (chunk_index >= 0),
        text            TEXT NOT NULL,
        embedding_model VARCHAR(120) NOT NULL,
        embedding_dim   INT NOT NULL CHECK (embedding_dim > 0),
        embedding       vector(384) NOT NULL,
        search_tsv      tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT uq_chunks_doc_page_idx UNIQUE (document_id, page, chunk_index)
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
        ON chunks USING hnsw (embedding vector_cosine_ops);

    CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv_gin
        ON chunks USING gin (search_tsv);
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def ingest_corpus(
    chunk_size: int = DEFAULT_CHUNK_WORDS,
    overlap: int = DEFAULT_OVERLAP_WORDS,
    force_rechunk: bool = False,
    embedder: EmbeddingProvider | None = None,
    max_docs: int | None = None,
) -> dict[str, Any]:
    ensure_rag_schema()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    accepted: list[dict[str, str]] = manifest["accepted"]
    if max_docs is not None:
        accepted = accepted[:max_docs]

    chunk_config = f"words={chunk_size},overlap={overlap}"
    provider = embedder or LocalBGEEmbeddingProvider()

    ingested_docs = 0
    skipped_docs = 0
    total_chunks_inserted = 0

    for doc in accepted:
        license_val = (doc.get("license") or "").strip()
        if not license_val:
            raise ValueError(f"Refusing to ingest unlicensed document: {doc.get('doc_key')}")

        pdf_path = RAW_KNOWLEDGE_DIR / doc["filename"]
        if not pdf_path.exists():
            print(f"  [skip-missing] {pdf_path.name}")
            continue

        content_hash = sha256_file(pdf_path)

        with engine.connect() as conn:
            existing = (
                conn.execute(
                    text(
                        "SELECT id, content_hash, chunk_config FROM documents WHERE doc_key = :dk"
                    ),
                    {"dk": doc["doc_key"]},
                )
                .mappings()
                .first()
            )

        if (
            existing
            and not force_rechunk
            and existing["content_hash"] == content_hash
            and existing["chunk_config"] == chunk_config
        ):
            skipped_docs += 1
            continue

        page_count, chunk_rows = extract_pdf_chunks(
            pdf_path, chunk_size=chunk_size, overlap=overlap
        )
        if not chunk_rows:
            print(f"  [skip-empty] {doc['doc_key']}")
            continue

        texts = [r["text"] for r in chunk_rows]
        vectors = provider.embed_documents(texts)

        with engine.begin() as conn:
            doc_id = conn.execute(
                text(
                    """
                    INSERT INTO documents
                        (doc_key, title, source_url, license, content_hash,
                         page_count, date_retrieved, chunk_config)
                    VALUES
                        (:doc_key, :title, :source_url, :license, :content_hash,
                         :page_count, :date_retrieved, :chunk_config)
                    ON CONFLICT (doc_key) DO UPDATE SET
                        title = EXCLUDED.title,
                        source_url = EXCLUDED.source_url,
                        license = EXCLUDED.license,
                        content_hash = EXCLUDED.content_hash,
                        page_count = EXCLUDED.page_count,
                        date_retrieved = EXCLUDED.date_retrieved,
                        chunk_config = EXCLUDED.chunk_config
                    RETURNING id
                    """
                ),
                {
                    "doc_key": doc["doc_key"],
                    "title": doc["title"],
                    "source_url": doc["url"],
                    "license": license_val,
                    "content_hash": content_hash,
                    "page_count": page_count,
                    "date_retrieved": doc["date_retrieved"],
                    "chunk_config": chunk_config,
                },
            ).scalar_one()

            # Replace chunks cleanly when re-ingesting changed content or new chunk_config
            conn.execute(text("DELETE FROM chunks WHERE document_id = :did"), {"did": doc_id})

            insert_params = [
                {
                    "document_id": doc_id,
                    "page": row["page"],
                    "chunk_index": row["chunk_index"],
                    "text": row["text"],
                    "embedding_model": provider.model_name,
                    "embedding_dim": provider.dimension,
                    "embedding": _vec_literal(vec),
                }
                for row, vec in zip(chunk_rows, vectors, strict=True)
            ]
            conn.execute(
                text(
                    """
                    INSERT INTO chunks
                        (document_id, page, chunk_index, text,
                         embedding_model, embedding_dim, embedding)
                    VALUES
                        (:document_id, :page, :chunk_index, :text,
                         :embedding_model, :embedding_dim, CAST(:embedding AS vector))
                    ON CONFLICT (document_id, page, chunk_index) DO NOTHING
                    """
                ),
                insert_params,
            )

        ingested_docs += 1
        total_chunks_inserted += len(chunk_rows)
        print(
            f"  [ingested] {doc['doc_key']} | {page_count} pages | "
            f"{len(chunk_rows)} chunks | {license_val}"
        )

    with engine.connect() as conn:
        doc_total = conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one()
        chunk_total = conn.execute(text("SELECT COUNT(*) FROM chunks")).scalar_one()

    summary = {
        "chunk_config": chunk_config,
        "embedding_model": provider.model_name,
        "embedding_dim": provider.dimension,
        "ingested_docs": ingested_docs,
        "skipped_docs": skipped_docs,
        "chunks_inserted_this_run": total_chunks_inserted,
        "db_documents_total": int(doc_total),
        "db_chunks_total": int(chunk_total),
    }
    print(f"[ok] ingestion complete: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-words", type=int, default=DEFAULT_CHUNK_WORDS)
    parser.add_argument("--overlap-words", type=int, default=DEFAULT_OVERLAP_WORDS)
    parser.add_argument("--force-rechunk", action="store_true")
    parser.add_argument("--max-docs", type=int, default=None)
    args = parser.parse_args()
    ingest_corpus(
        chunk_size=args.chunk_words,
        overlap=args.overlap_words,
        force_rechunk=args.force_rechunk,
        max_docs=args.max_docs,
    )


if __name__ == "__main__":
    main()
