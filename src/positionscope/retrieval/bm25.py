"""Reproducible Okapi BM25 lexical retriever with stable tie-breaking."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence

from positionscope.schemas import ChunkRecord

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


@dataclass
class RetrievalHit:
    chunk: ChunkRecord
    score: float
    rank: int  # 1-indexed


class BM25Retriever:
    """Lightweight, deterministic Okapi BM25 index over document chunks."""

    def __init__(self, chunks: Sequence[ChunkRecord], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks: List[ChunkRecord] = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_freqs: List[Counter[str]] = []
        self._doc_lens: List[int] = []
        self._idf: Dict[str, float] = {}

        df: Counter[str] = Counter()
        for chunk in self.chunks:
            tokens = _tokenize(chunk.text)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self.chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs > 0 else 0.0
        for term, freq in df.items():
            # Standard Okapi BM25+ smoothed IDF (non-negative)
            self._idf[term] = math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalHit]:
        if not self.chunks or top_k <= 0:
            return []

        query_tokens = _tokenize(query)
        scored: List[tuple[float, str, int]] = []

        for idx, chunk in enumerate(self.chunks):
            tf_map = self._doc_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            if self._avgdl > 0:
                denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                for term in query_tokens:
                    tf = tf_map.get(term, 0)
                    if tf == 0:
                        continue
                    idf = self._idf.get(term, 0.0)
                    score += idf * ((tf * (self.k1 + 1.0)) / (tf + denom_base))
            # Sort by descending score, then ascending chunk_id for stable tie-breaking
            scored.append((-score, chunk.chunk_id, idx))

        scored.sort()
        hits: List[RetrievalHit] = []
        for rank, (neg_score, _cid, idx) in enumerate(scored[:top_k], start=1):
            hits.append(RetrievalHit(chunk=self.chunks[idx], score=round(-neg_score, 6), rank=rank))
        return hits
