"""Hybrid retriever combining BM25 and Dense retrieval via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import Dict, List, Sequence

from positionscope.retrieval.bm25 import BM25Retriever, RetrievalHit
from positionscope.retrieval.dense import DenseRetriever
from positionscope.schemas import ChunkRecord


class HybridRetriever:
    """Combines lexical BM25 and dense cosine similarity using Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        *,
        rrf_k: int = 60,
        prefer_neural: bool = False,
    ) -> None:
        self.chunks = list(chunks)
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(self.chunks)
        self.dense = DenseRetriever(self.chunks, prefer_neural=prefer_neural)
        self.backend_name = f"hybrid_rrf(bm25+{self.dense.backend_name},k={rrf_k})"

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalHit]:
        if not self.chunks or top_k <= 0:
            return []

        pool_k = min(len(self.chunks), max(top_k * 2, 20))
        bm25_hits = self.bm25.retrieve(query, top_k=pool_k)
        dense_hits = self.dense.retrieve(query, top_k=pool_k)

        chunk_by_id: Dict[str, ChunkRecord] = {c.chunk_id: c for c in self.chunks}
        rrf_scores: Dict[str, float] = {}

        for hit in bm25_hits:
            cid = hit.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + hit.rank))
        for hit in dense_hits:
            cid = hit.chunk.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + hit.rank))

        ranked = sorted(
            ((-score, cid) for cid, score in rrf_scores.items()),
            key=lambda item: (item[0], item[1]),
        )
        return [
            RetrievalHit(chunk=chunk_by_id[cid], score=round(-neg_score, 6), rank=rank)
            for rank, (neg_score, cid) in enumerate(ranked[:top_k], start=1)
        ]
