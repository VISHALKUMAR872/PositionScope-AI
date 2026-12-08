"""Dense vector retriever with optional SentenceTransformers + FAISS and sparse TF-IDF cosine fallback."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from positionscope.retrieval.bm25 import RetrievalHit
from positionscope.schemas import ChunkRecord

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokenize_terms(text: str) -> List[str]:
    words = _WORD_RE.findall(text.lower())
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


class DenseRetriever:
    """Vector similarity retriever.

    Uses SentenceTransformers + FAISS CPU when installed and `prefer_neural=True`;
    otherwise builds a memory-efficient sparse inverted-index TF-IDF cosine retriever
    (scales cleanly to 10k-100k+ passages without allocating a dense N x V matrix).
    """

    def __init__(
        self,
        chunks: Sequence[ChunkRecord],
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        prefer_neural: bool = False,
    ) -> None:
        self.chunks: List[ChunkRecord] = list(chunks)
        self.model_name = model_name
        self.backend_name = "tfidf_cosine_sparse"
        self._st_model: Any = None
        self._faiss_index: Any = None
        self._idf: Dict[str, float] = {}
        self._postings: Dict[str, List[Tuple[int, float]]] = {}

        if not self.chunks:
            return

        if prefer_neural and self._try_build_neural_index():
            return

        self._build_sparse_tfidf_index()

    def _try_build_neural_index(self) -> bool:
        try:
            import faiss  # type: ignore
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer(self.model_name)
            texts = [c.text for c in self.chunks]
            emb = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
            index = faiss.IndexFlatIP(emb.shape[1])
            index.add(emb)
            self._st_model = model
            self._faiss_index = index
            self.backend_name = f"sentence_transformers_faiss:{self.model_name}"
            return True
        except Exception:
            return False

    def _build_sparse_tfidf_index(self) -> None:
        doc_tfs: List[Counter[str]] = []
        df: Counter[str] = Counter()
        for chunk in self.chunks:
            tf = Counter(_tokenize_terms(chunk.text))
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1

        n_docs = len(self.chunks)
        self._idf = {
            term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0
            for term, freq in df.items()
        }

        postings: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for doc_idx, tf in enumerate(doc_tfs):
            weights: Dict[str, float] = {}
            norm_sq = 0.0
            for term, count in tf.items():
                w = (1.0 + math.log(count)) * self._idf[term]
                weights[term] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq)
            if norm > 0.0:
                inv_norm = 1.0 / norm
                for term, w in weights.items():
                    postings[term].append((doc_idx, w * inv_norm))
        self._postings = dict(postings)

    def retrieve(self, query: str, top_k: int = 10) -> List[RetrievalHit]:
        if not self.chunks or top_k <= 0:
            return []

        k = min(top_k, len(self.chunks))
        if self._st_model is not None and self._faiss_index is not None:
            q_emb = self._st_model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype(
                np.float32
            )
            scores, indices = self._faiss_index.search(q_emb, k)
            hits: List[RetrievalHit] = []
            for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
                if idx < 0:
                    continue
                hits.append(RetrievalHit(chunk=self.chunks[int(idx)], score=round(float(score), 6), rank=rank))
            return hits

        q_tf = Counter(_tokenize_terms(query))
        q_weights: Dict[str, float] = {}
        q_norm_sq = 0.0
        for term, count in q_tf.items():
            idf = self._idf.get(term)
            if idf is not None:
                w = (1.0 + math.log(count)) * idf
                q_weights[term] = w
                q_norm_sq += w * w

        doc_scores: Dict[int, float] = defaultdict(float)
        if q_norm_sq > 0.0:
            inv_q_norm = 1.0 / math.sqrt(q_norm_sq)
            for term, qw in q_weights.items():
                qw_norm = qw * inv_q_norm
                for doc_idx, dw_norm in self._postings.get(term, ()):
                    doc_scores[doc_idx] += qw_norm * dw_norm

        # Score matching docs first; pad with 0.0-score docs only if fewer than k matched
        scored = [(-score, self.chunks[idx].chunk_id, idx) for idx, score in doc_scores.items()]
        if len(scored) < k:
            seen = set(doc_scores.keys())
            for idx in range(len(self.chunks)):
                if idx not in seen:
                    scored.append((0.0, self.chunks[idx].chunk_id, idx))
                    if len(scored) >= k:
                        break
        scored.sort()
        return [
            RetrievalHit(chunk=self.chunks[idx], score=round(-neg_score, 6), rank=rank)
            for rank, (neg_score, _cid, idx) in enumerate(scored[:k], start=1)
        ]
