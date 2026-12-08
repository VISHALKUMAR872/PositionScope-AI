"""Unit tests for PDF, DOCX, and TXT document extraction, chunking, and upload security."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from docx import Document as DocxDocument
from fpdf import FPDF
from fpdf.enums import XPos, YPos

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.ingestion import (
    ingest_document_bytes,
    sanitize_filename,
    validate_upload,
)


class TestIngestionFormats(unittest.TestCase):
    def test_pdf_fixture_extraction_and_chunking(self) -> None:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(
            pdf.epw,
            10,
            "Northbridge University attendance requirement is 75% for lab courses.",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf_bytes = bytes(pdf.output())

        with tempfile.TemporaryDirectory() as tmp:
            rec, chunks, text = ingest_document_bytes(
                "policy.pdf",
                pdf_bytes,
                uploads_dir=Path(tmp),
                chunk_size=100,
                chunk_overlap=10,
            )
            self.assertEqual(rec.file_type, "pdf")
            self.assertGreaterEqual(len(chunks), 1)
            self.assertIn("75%", text)

    def test_docx_fixture_extraction_including_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = Path(tmp) / "handbook.docx"
            doc = DocxDocument()
            doc.add_paragraph("Veridian Labs remote ergonomic stipend is $750 per year.")
            tbl = doc.add_table(rows=1, cols=2)
            tbl.cell(0, 0).text = "Parental Leave"
            tbl.cell(0, 1).text = "16 weeks"
            doc.save(str(docx_path))

            rec, chunks, text = ingest_document_bytes(
                "handbook.docx",
                docx_path.read_bytes(),
                uploads_dir=Path(tmp) / "uploads",
                chunk_size=100,
                chunk_overlap=10,
            )
            self.assertEqual(rec.file_type, "docx")
            self.assertEqual(rec.extraction_method, "python-docx")
            self.assertGreaterEqual(len(chunks), 1)
            self.assertIn("$750", text)
            self.assertIn("16 weeks", text)

    def test_upload_security_guards(self) -> None:
        self.assertEqual(sanitize_filename("../../etc/passwd"), "passwd")
        with self.assertRaises(ValueError):
            validate_upload("script.exe", 100)
        with self.assertRaises(ValueError):
            validate_upload("huge.txt", 30 * 1024 * 1024, max_upload_mb=25)


if __name__ == "__main__":
    unittest.main()
