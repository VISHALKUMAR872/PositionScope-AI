"""Document and chunk schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from pydantic import Field

from positionscope.schemas.base import CompatModel


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentRecord(CompatModel):
    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int = 0
    stored_path: Optional[str] = None
    extraction_method: str = "unknown"
    status: str = "ready"
    chunk_size: int = 500
    chunk_overlap: int = 75
    chunk_count: int = 0
    character_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class ChunkRecord(CompatModel):
    chunk_id: str
    source_document_id: str
    source_filename: str
    page_number: Optional[int] = None
    chunk_index: int
    text: str
    character_count: int
    token_count: Optional[int] = None
    tokenization_method: str = "char_approx_4"
    metadata: Dict[str, Any] = Field(default_factory=dict)
