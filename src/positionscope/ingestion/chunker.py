"""Token-aware text chunker with configurable size and overlap."""

from __future__ import annotations

from typing import List, Optional

from positionscope.context.token_counter import TokenCounter
from positionscope.ingestion.extractors import ExtractedPage
from positionscope.schemas import ChunkRecord


def chunk_text(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    token_counter: Optional[TokenCounter] = None,
) -> List[str]:
    """Split text into overlapping chunks measured in tokens."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    counter = token_counter or TokenCounter()
    spans = counter.encode_spans(cleaned)
    if not spans:
        return [cleaned]

    if len(spans) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    step = chunk_size - chunk_overlap
    start_idx = 0
    while start_idx < len(spans):
        end_idx = min(start_idx + chunk_size, len(spans))
        char_start = spans[start_idx][0]
        char_end = spans[end_idx - 1][1]
        piece = cleaned[char_start:char_end].strip()
        if piece:
            chunks.append(piece)
        if end_idx >= len(spans):
            break
        start_idx += step
    return chunks


def chunk_extracted_pages(
    pages: List[ExtractedPage],
    *,
    source_document_id: str,
    source_filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    token_counter: Optional[TokenCounter] = None,
) -> List[ChunkRecord]:
    """Chunk extracted pages while preserving page numbers and token counts."""
    counter = token_counter or TokenCounter()
    records: List[ChunkRecord] = []
    global_idx = 0

    for page in pages:
        pieces = chunk_text(
            page.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            token_counter=counter,
        )
        for piece in pieces:
            chunk_id = f"{source_document_id}_chunk_{global_idx:04d}"
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    source_document_id=source_document_id,
                    source_filename=source_filename,
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    text=piece,
                    character_count=len(piece),
                    token_count=counter.count(piece),
                    tokenization_method=counter.method_name,
                    metadata={"chunk_size": chunk_size, "chunk_overlap": chunk_overlap},
                )
            )
            global_idx += 1
    return records
