"""Persistent corpus-hash index cache for BM25 and TF-IDF retrievers."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

from positionscope.schemas import ChunkRecord

T = TypeVar("T")


def compute_corpus_hash(chunks: Sequence[ChunkRecord]) -> str:
    """Compute a deterministic SHA-256 fingerprint over ordered chunk IDs and text."""
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda x: x.chunk_id):
        h.update(c.chunk_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(c.text.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def load_or_build_index(
    *,
    method: str,
    chunks: Sequence[ChunkRecord],
    builder: Callable[[], T],
    cache_dir: Path | None = None,
) -> tuple[T, bool]:
    """Load a cached retriever index keyed by corpus hash, or build and persist it.

    Returns:
        (retriever_instance, cache_hit)
    """
    if cache_dir is None:
        return builder(), False

    cache_dir.mkdir(parents=True, exist_ok=True)
    corpus_hash = compute_corpus_hash(chunks)
    cache_path = cache_dir / f"{method}_{corpus_hash}.pkl"

    if cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                obj: Any = pickle.load(fh)
            return obj, True
        except Exception:
            pass

    obj = builder()
    try:
        with cache_path.open("wb") as fh:
            pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        pass
    return obj, False
