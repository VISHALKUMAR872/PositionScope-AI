"""Unit tests for Exact Match, Token F1, Evidence Precision/Recall, and Position-Bias metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.evaluation import (
    compute_position_bias_summary,
    evidence_precision_recall,
    exact_match,
    retrieval_recall_at_k,
    token_f1,
)
from positionscope.schemas import TestCaseResult


class TestMetrics(unittest.TestCase):
    def test_exact_match_normalization_and_aliases(self) -> None:
        self.assertEqual(exact_match("  75%  ", "75%"), 1.0)
        self.assertEqual(exact_match("Seventy-Five Percent.", "75%", aliases=["seventy-five percent"]), 1.0)
        self.assertEqual(exact_match("14   calendar days!", "14 calendar days"), 1.0)
        self.assertEqual(exact_match("80%", "75%"), 0.0)
        self.assertEqual(exact_match("", "75%"), 0.0)

    def test_token_f1_overlap_and_edge_cases(self) -> None:
        self.assertEqual(token_f1("14 calendar days", "14 calendar days"), 1.0)
        # Partial overlap: pred={"14", "days"} (len 2), ref={"14", "calendar", "days"} (len 3), overlap=2
        # P = 1.0, R = 2/3, F1 = 2*(1*(2/3))/(1+2/3) = 0.8
        self.assertAlmostEqual(token_f1("14 days", "14 calendar days"), 0.8, places=5)
        self.assertEqual(token_f1("completely wrong", "75%"), 0.0)
        self.assertEqual(token_f1("", "75%"), 0.0)
        self.assertEqual(token_f1("", ""), 1.0)
        # Alias maximum
        self.assertEqual(token_f1("fourteen days", "14 calendar days", aliases=["fourteen days"]), 1.0)

    def test_retrieval_and_evidence_metrics(self) -> None:
        self.assertEqual(retrieval_recall_at_k(["c1", "c2", "c3"], ["c2"]), 1.0)
        self.assertEqual(retrieval_recall_at_k(["c1", "c3"], ["c2"]), 0.0)
        self.assertEqual(retrieval_recall_at_k(["c1", "c2"], ["c2", "c4"]), 0.5)
        self.assertIsNone(retrieval_recall_at_k(["c1"], []))

        prec, rec = evidence_precision_recall(["c1", "c2"], ["c2"])
        self.assertEqual(prec, 0.5)
        self.assertEqual(rec, 1.0)
        self.assertEqual(evidence_precision_recall([], ["c2"]), (0.0, 0.0))
        self.assertEqual(evidence_precision_recall(["c1"], []), (None, None))

    def test_position_bias_gap_and_range(self) -> None:
        # Known U-shaped example: 0% -> 1.0, 50% -> 0.25, 100% -> 0.75
        # Edge mean = (1.0 + 0.75) / 2 = 0.875; edge-to-middle gap = 0.875 - 0.25 = 0.625
        # Position range = 1.0 - 0.25 = 0.75; bins 25 and 75 should be None (not 0.0)
        samples = [
            (0.05, 1.0),
            (0.08, 1.0),
            (0.49, 0.0),
            (0.51, 0.5),
            (0.95, 1.0),
            (0.98, 0.5),
        ]
        results = [
            TestCaseResult(
                result_id=f"r_{i}",
                run_id="run_1",
                case_id=f"c_{i}",
                provider="mock",
                model="m1",
                evaluation_mode="controlled_oracle",
                strategy="baseline_order",
                context_length_chunks=10,
                context_tokens=500,
                actual_position=pos,
                question="q?",
                answer_exact_match=em,
                answer_f1=em,
            )
            for i, (pos, em) in enumerate(samples)
        ]
        summary = compute_position_bias_summary(results, min_bin_samples=2)
        self.assertAlmostEqual(summary["em_by_bin"][0], 1.0)
        self.assertAlmostEqual(summary["em_by_bin"][50], 0.25)
        self.assertAlmostEqual(summary["em_by_bin"][100], 0.75)
        self.assertIsNone(summary["em_by_bin"][25])
        self.assertIsNone(summary["em_by_bin"][75])
        self.assertAlmostEqual(summary["edge_to_middle_gap_em"], 0.625)
        self.assertAlmostEqual(summary["position_range_em"], 0.75)


if __name__ == "__main__":
    unittest.main()
