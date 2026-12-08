"""Lightweight deterministic reranker for retrieved candidate passages."""

from __future__ import annotations

import re
from typing import List, Sequence

from positionscope.retrieval.bm25 import RetrievalHit

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "for", "in", "to", "on", "at", "by", "or",
    "and", "how", "many", "long", "does", "do", "are", "be", "from", "with", "within",
}


class PassageReranker:
    """Re-scores retrieved hits using query-term coverage, phrase matches, and original rank."""

    def __init__(self, *, alpha_coverage: float = 0.65, alpha_base: float = 0.35) -> None:
        self.alpha_coverage = alpha_coverage
        self.alpha_base = alpha_base
        self.backend_name = "lexical_coverage_reranker_v1"

    def rerank(self, query: str, hits: Sequence[RetrievalHit], top_k: int | None = None) -> List[RetrievalHit]:
        if not hits:
            return []

        q_words = [w for w in _WORD_RE.findall(query.lower()) if w not in _STOPWORDS and len(w) > 1]
        q_set = set(q_words)
        q_bigrams = {f"{q_words[i]} {q_words[i + 1]}" for i in range(len(q_words) - 1)}

        max_base = max((h.score for h in hits), default=1.0) or 1.0
        rescored: List[tuple[float, str, RetrievalHit]] = []

        for hit in hits:
            text_lower = hit.chunk.text.lower()
            t_set = set(_WORD_RE.findall(text_lower))
            term_cov = (len(q_set & t_set) / len(q_set)) if q_set else 0.0
            bigram_bonus = (
                sum(1 for bg in q_bigrams if bg in text_lower) / max(len(q_bigrams), 1)
                if q_bigrams
                else 0.0
            )
            norm_base = hit.score / max_base if max_base > 0 else 0.0
            combined = (
                self.alpha_coverage * (0.75 * term_cov + 0.25 * bigram_bonus)
                + self.alpha_base * norm_base
            )
            rescored.append((-combined, hit.chunk.chunk_id, hit))

        rescored.sort(key=lambda item: (item[0], item[1]))
        limit = top_k if top_k is not None else len(rescored)
        return [
            RetrievalHit(chunk=orig.chunk, score=round(-neg_score, 6), rank=rank)
            for rank, (neg_score, _cid, orig) in enumerate(rescored[:limit], start=1)
        ]
