"""Unit tests for v25 reviewer fixes: string-boolean parsing, HotpotQA normalization, and isolated query template."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from positionscope.evaluation.answer_metrics import (
    exact_match,
    exact_match_hotpotqa,
    normalize_answer_hotpotqa,
    token_f1_hotpotqa,
)
from positionscope.experiments.parser import parse_qa_response
from positionscope.experiments.prompts import build_qa_messages, compute_prompt_hash


class TestV25ReviewerFixes(unittest.TestCase):
    def test_parser_handles_string_boolean_false(self) -> None:
        raw = '{"answer": "Paris", "evidence_ids": ["c1"], "abstained": "false"}'
        parsed = parse_qa_response(raw)
        self.assertEqual(parsed.parse_status, "ok")
        self.assertFalse(parsed.abstained)

        raw_true = '{"answer": "", "evidence_ids": [], "abstained": "true"}'
        self.assertTrue(parse_qa_response(raw_true).abstained)

    def test_hotpotqa_standard_article_stripping(self) -> None:
        self.assertEqual(exact_match("the Beatles", "Beatles"), 0.0)
        self.assertEqual(exact_match_hotpotqa("the Beatles", "Beatles"), 1.0)
        self.assertEqual(normalize_answer_hotpotqa("An Apple in the Basket"), "apple in basket")
        self.assertEqual(token_f1_hotpotqa("the Beatles", "Beatles"), 1.0)

    def test_isolated_q_after_schema_before_template(self) -> None:
        msgs = build_qa_messages(
            "Who won?",
            "[Chunk ID: c1]\nAlice won.",
            prompt_template="json_q_after_schema_before",
        )
        body = msgs[1]["content"]
        self.assertLess(body.index("Return valid JSON only"), body.index("Document context:"))
        self.assertLess(body.index("Document context:"), body.index("Question:"))
        self.assertNotEqual(
            compute_prompt_hash("json_q_after_schema_before"),
            compute_prompt_hash("json_q_after"),
        )


if __name__ == "__main__":
    unittest.main()
