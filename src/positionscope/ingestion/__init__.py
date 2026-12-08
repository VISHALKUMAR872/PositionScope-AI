"""Document ingestion package exports."""

from positionscope.ingestion.chunker import chunk_extracted_pages, chunk_text
from positionscope.ingestion.extractors import (
    ALLOWED_EXTENSIONS,
    ExtractedPage,
    ExtractionResult,
    extract_text_from_file,
    ingest_document_bytes,
    normalize_whitespace,
    sanitize_filename,
    validate_upload,
)

__all__ = [
    "ALLOWED_EXTENSIONS",
    "ExtractedPage",
    "ExtractionResult",
    "chunk_extracted_pages",
    "chunk_text",
    "extract_text_from_file",
    "ingest_document_bytes",
    "normalize_whitespace",
    "sanitize_filename",
    "validate_upload",
]
