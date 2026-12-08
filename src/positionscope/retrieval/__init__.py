"""Retrieval package exports and cached retriever factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from positionscope.retrieval.bm25 import BM25Retriever, RetrievalHit
from positionscope.retrieval.cache import compute_corpus_hash, load_or_build_index
from positionscope.retrieval.dense import DenseRetriever
from positionscope.retrieval.hybrid import HybridRetriever
from positionscope.retrieval.reranker import PassageReranker
from positionscope.schemas import ChunkRecord


def create_retriever(
    method: str,
    chunks: Sequence[ChunkRecord],
    *,
    cache_dir: Optional[Path] = None,
) -> Any:
    ret: Any
    if method == "bm25":
        ret, _ = load_or_build_index(
            method="bm25", chunks=chunks, builder=lambda: BM25Retriever(chunks), cache_dir=cache_dir
        )
        return ret
    if method in ("tfidf_cosine", "dense"):
        ret, _ = load_or_build_index(
            method=method,
            chunks=chunks,
            builder=lambda: DenseRetriever(chunks, prefer_neural=(method == "dense")),
            cache_dir=cache_dir,
        )
        return ret
    if method == "hybrid":
        ret, _ = load_or_build_index(
            method="hybrid",
            chunks=chunks,
            builder=lambda: HybridRetriever(chunks),
            cache_dir=cache_dir,
        )
        return ret
    raise ValueError(
        f"Unsupported retrieval method: '{method}'. Expected bm25, tfidf_cosine, dense, or hybrid."
    )


__all__ = [
    "BM25Retriever",
    "DenseRetriever",
    "HybridRetriever",
    "PassageReranker",
    "RetrievalHit",
    "compute_corpus_hash",
    "create_retriever",
    "load_or_build_index",
]
