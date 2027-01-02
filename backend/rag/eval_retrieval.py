"""Evaluate retrieval configs (vector, text, hybrid_rrf, hybrid_rerank) on tune/heldout splits.

Supports:
- `--split tune` (eval/retrieval_tune.jsonl, 20 questions) for chunk-size & FTS selection.
- `--split heldout` (eval/retrieval_heldout.jsonl, 10 questions) run ONCE after locking choices.
- Reports exact raw hit counts (e.g., 19/20) next to every rate.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
from sqlalchemy import text

from db.session import engine
from etl.config import REPO_ROOT
from ml.config import MLFLOW_TRACKING_URI, ensure_dirs, get_git_commit_hash
from rag.retriever import RetrievalMode, get_embedder, get_reranker, retrieve

SPLIT_PATHS = {
    "tune": REPO_ROOT / "eval" / "retrieval_tune.jsonl",
    "heldout": REPO_ROOT / "eval" / "retrieval_heldout.jsonl",
    "all": REPO_ROOT / "eval" / "retrieval_eval.jsonl",
}
MLFLOW_RAG_EXPERIMENT = "autosense-sprint4-rag"
MODES: tuple[RetrievalMode, ...] = ("vector", "text", "hybrid_rrf", "hybrid_rerank")


def _load_eval_set(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_split(
    split: str,
    label: str,
    k: int = 5,
    log_mlflow: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    ensure_dirs()
    eval_path = SPLIT_PATHS[split]
    eval_items = _load_eval_set(eval_path)
    commit_hash = get_git_commit_hash()

    with engine.connect() as conn:
        doc_count = int(conn.execute(text("SELECT COUNT(*) FROM documents")).scalar_one())
        chunk_count = int(conn.execute(text("SELECT COUNT(*) FROM chunks")).scalar_one())
        chunk_cfg = str(
            conn.execute(text("SELECT chunk_config FROM documents LIMIT 1")).scalar_one()
        )
        emb_model = str(
            conn.execute(text("SELECT embedding_model FROM chunks LIMIT 1")).scalar_one()
        )
        emb_dim = int(conn.execute(text("SELECT embedding_dim FROM chunks LIMIT 1")).scalar_one())

    embedder = get_embedder()
    reranker = get_reranker()

    if log_mlflow:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_RAG_EXPERIMENT)

    mode_results: dict[str, Any] = {}
    n = len(eval_items)
    print(
        f"[info] split={split} (n={n}) | label={label} | "
        f"chunk_config={chunk_cfg} | docs={doc_count} | chunks={chunk_count}"
    )

    for mode in MODES:
        hits_page = 0
        hits_doc = 0
        rr_page_sum = 0.0
        rr_doc_sum = 0.0

        for item in eval_items:
            q = item["question"]
            gold_doc = item["doc_key"]
            gold_page = int(item["page"])
            retrieved = retrieve(
                query=q,
                k=k,
                mode=mode,
                embedder=embedder,
                reranker=reranker if mode == "hybrid_rerank" else None,
            )

            rank_page = None
            rank_doc = None
            for rank, hit in enumerate(retrieved, start=1):
                if rank_doc is None and hit.doc_key == gold_doc:
                    rank_doc = rank
                if rank_page is None and hit.doc_key == gold_doc and hit.page == gold_page:
                    rank_page = rank

            if rank_page is not None:
                hits_page += 1
                rr_page_sum += 1.0 / rank_page
            if rank_doc is not None:
                hits_doc += 1
                rr_doc_sum += 1.0 / rank_doc

        metrics = {
            "hits_doc_page": hits_page,
            "total": n,
            "recall_at_5_doc_page": round(hits_page / n, 4),
            "mrr_at_5_doc_page": round(rr_page_sum / n, 4),
            "hits_doc": hits_doc,
            "recall_at_5_doc": round(hits_doc / n, 4),
            "mrr_at_5_doc": round(rr_doc_sum / n, 4),
        }

        run_id = None
        if log_mlflow:
            with mlflow.start_run(run_name=f"rag__{label}__{split}__{mode}") as run:
                mlflow.log_params(
                    {
                        "label": label,
                        "split": split,
                        "mode": mode,
                        "k": k,
                        "eval_size": n,
                        "chunk_config": chunk_cfg,
                        "embedding_model": emb_model,
                        "embedding_dim": emb_dim,
                        "reranker_model": (
                            "BAAI/bge-reranker-base" if mode == "hybrid_rerank" else "none"
                        ),
                        "doc_count": doc_count,
                        "chunk_count": chunk_count,
                        "git_commit": commit_hash,
                    }
                )
                mlflow.log_metrics(
                    {
                        "recall_at_5_doc_page": metrics["recall_at_5_doc_page"],
                        "mrr_at_5_doc_page": metrics["mrr_at_5_doc_page"],
                        "recall_at_5_doc": metrics["recall_at_5_doc"],
                        "mrr_at_5_doc": metrics["mrr_at_5_doc"],
                    }
                )
                run_id = run.info.run_id

        mode_results[mode] = {**metrics, "mlflow_run_id": run_id}
        print(
            f"  [{label}__{split}__{mode}] R@5(doc+page)={hits_page}/{n} "
            f"({metrics['recall_at_5_doc_page']:.4f}) MRR={metrics['mrr_at_5_doc_page']:.4f} | "
            f"R@5(doc)={hits_doc}/{n} ({metrics['recall_at_5_doc']:.4f}) "
            f"MRR={metrics['mrr_at_5_doc']:.4f}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "split": split,
        "eval_set_path": eval_path.relative_to(REPO_ROOT).as_posix(),
        "eval_set_size": n,
        "chunk_config": chunk_cfg,
        "embedding_model": emb_model,
        "embedding_dim": emb_dim,
        "reranker_model": "BAAI/bge-reranker-base",
        "doc_count": doc_count,
        "chunk_count": chunk_count,
        "k": k,
        "git_commit": commit_hash,
        "mlflow_experiment": MLFLOW_RAG_EXPERIMENT,
        "configs": mode_results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[ok] wrote {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "heldout", "all"], default="tune")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    out_path = Path(args.out) if args.out else None
    evaluate_split(split=args.split, label=args.label, out_path=out_path)


if __name__ == "__main__":
    main()
