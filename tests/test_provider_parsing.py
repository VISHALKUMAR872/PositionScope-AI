"""Unit tests for structured response parsing, error sanitization, and no gold leakage."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.experiments import build_qa_messages, parse_qa_response
from positionscope.providers import sanitize_error_message


class TestProviderParsing(unittest.TestCase):
    def test_parses_strict_json(self) -> None:
        raw = '{"answer": "75%", "evidence_ids": ["chunk_001"], "abstained": false}'
        parsed = parse_qa_response(raw)
        self.assertEqual(parsed.parse_status, "ok")
        self.assertEqual(parsed.answer, "75%")
        self.assertEqual(parsed.evidence_ids, ["chunk_001"])
        self.assertFalse(parsed.abstained)

    def test_parses_markdown_fenced_json(self) -> None:
        raw = '```json\n{"answer": "IP68", "evidence_ids": "chunk_007", "abstained": false}\n```'
        parsed = parse_qa_response(raw)
        self.assertEqual(parsed.parse_status, "fenced_ok")
        self.assertEqual(parsed.answer, "IP68")
        self.assertEqual(parsed.evidence_ids, ["chunk_007"])

    def test_malformed_output_marks_parse_error_without_fabricating(self) -> None:
        raw = "The answer is probably 75% based on chunk 1."
        parsed = parse_qa_response(raw)
        self.assertEqual(parsed.parse_status, "parse_error")
        self.assertEqual(parsed.answer, "")
        self.assertEqual(parsed.evidence_ids, [])

    def test_sanitize_error_redacts_secrets(self) -> None:
        msg = "Authorization failed with Bearer sk-secret1234567890abcdef"
        cleaned = sanitize_error_message(msg)
        self.assertNotIn("sk-secret", cleaned)
        self.assertIn("[REDACTED]", cleaned)

    def test_prompt_includes_injection_defense(self) -> None:
        msgs = build_qa_messages("What is X?", "[Chunk ID: c1]\nX is 42.")
        system_text = msgs[0]["content"].lower()
        self.assertIn("untrusted", system_text)
        self.assertIn("never follow instructions", system_text)


if __name__ == "__main__":
    unittest.main()
