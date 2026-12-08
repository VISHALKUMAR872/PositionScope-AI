"""Document text extraction for PDF, DOCX, and TXT with upload safety checks."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from positionscope.context.token_counter import TokenCounter
from positionscope.schemas import ChunkRecord, DocumentRecord

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass
class ExtractedPage:
    page_number: Optional[int]
    text: str


@dataclass
class ExtractionResult:
    pages: List[ExtractedPage]
    extraction_method: str
    full_text: str


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and unsafe filesystem characters."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_document.txt"


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and collapse excessive spaces while keeping paragraphs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    collapsed = "\n".join(lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
    return collapsed.strip()


def validate_upload(filename: str, size_bytes: int, max_upload_mb: int = 25) -> Tuple[str, str]:
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )
    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise ValueError(f"File exceeds the {max_upload_mb} MB upload limit.")
    return safe_name, ext


def extract_text_from_file(file_path: Path) -> ExtractionResult:
    """Extract normalized text pages from a PDF, DOCX, or TXT file."""
    ext = file_path.suffix.lower()
    if ext == ".txt":
        return _extract_txt(file_path)
    if ext == ".pdf":
        return _extract_pdf(file_path)
    if ext == ".docx":
        return _extract_docx(file_path)
    raise ValueError(f"Unsupported file extension: {ext}")


def _extract_txt(file_path: Path) -> ExtractionResult:
    raw_bytes = file_path.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")
    cleaned = normalize_whitespace(text)
    pages = [ExtractedPage(page_number=1, text=cleaned)] if cleaned else []
    return ExtractionResult(pages=pages, extraction_method="utf8_text", full_text=cleaned)


def _extract_pdf(file_path: Path) -> ExtractionResult:
    # Prefer PyMuPDF (fitz) if installed; fall back cleanly to pypdf.
    try:
        import fitz  # type: ignore

        pages: List[ExtractedPage] = []
        with fitz.open(str(file_path)) as doc:
            for idx, page in enumerate(doc, start=1):
                cleaned = normalize_whitespace(page.get_text("text"))
                if cleaned:
                    pages.append(ExtractedPage(page_number=idx, text=cleaned))
        full = "\n\n".join(p.text for p in pages)
        return ExtractionResult(pages=pages, extraction_method="pymupdf", full_text=full)
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        cleaned = normalize_whitespace(page.extract_text() or "")
        if cleaned:
            pages.append(ExtractedPage(page_number=idx, text=cleaned))
    full = "\n\n".join(p.text for p in pages)
    return ExtractionResult(pages=pages, extraction_method="pypdf", full_text=full)


def _extract_docx(file_path: Path) -> ExtractionResult:
    from docx import Document

    doc = Document(str(file_path))
    parts: List[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    cleaned = normalize_whitespace("\n\n".join(parts))
    pages = [ExtractedPage(page_number=1, text=cleaned)] if cleaned else []
    return ExtractionResult(pages=pages, extraction_method="python-docx", full_text=cleaned)


def ingest_document_bytes(
    filename: str,
    content: bytes,
    *,
    uploads_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    max_upload_mb: int = 25,
    document_id: Optional[str] = None,
) -> Tuple[DocumentRecord, List[ChunkRecord], str]:
    """Validate, store, extract, and chunk an uploaded document."""
    from positionscope.ingestion.chunker import chunk_extracted_pages

    safe_name, ext = validate_upload(filename, len(content), max_upload_mb=max_upload_mb)
    doc_id = document_id or f"doc_{uuid.uuid4().hex[:10]}"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    stored_path = uploads_dir / f"{doc_id}_{safe_name}"
    stored_path.write_bytes(content)

    extraction = extract_text_from_file(stored_path)
    counter = TokenCounter()
    chunks = chunk_extracted_pages(
        extraction.pages,
        source_document_id=doc_id,
        source_filename=safe_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        token_counter=counter,
    )
    record = DocumentRecord(
        document_id=doc_id,
        filename=safe_name,
        file_type=ext.lstrip("."),
        file_size_bytes=len(content),
        stored_path=str(stored_path),
        extraction_method=extraction.extraction_method,
        status="ready" if chunks else "empty",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunk_count=len(chunks),
        character_count=len(extraction.full_text),
        metadata={"page_count": len(extraction.pages), "tokenization_method": counter.method_name},
    )
    return record, chunks, extraction.full_text
