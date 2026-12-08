"""Unit tests for v10 P0/P1 statistical upgrades:
1. Unbalanced short-context bins (e.g., 5 chunks) excluded from position-interaction slopes
2. Case-level 95% bootstrap CIs per context length
3. Paired 20-vs-40 context-length comparison (Delta EM_i = EM_40,i - EM_20,i)
4. Case-aggregated question category metrics (preventing pseudoreplication)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.evaluation import (
    compute_error_analysis_by_category,
    compute_position_x_length_interaction,
    paired_context_length_comparison,
)
from positionscope.schemas import TestCaseResult


def _row(
    idx: int,
    *,
    case_id: str,
    ctx_len: int,
    pos_bin: int,
    em: float,
    f1: float | None = None,
    cat: str = "bridge_entity",
) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{idx}",
        run_id="run_v10",
        case_id=case_id,
        provider="ollama",
        model="qwen3.5:4b",
        evaluation_mode="controlled_oracle",
        strategy="baseline_order",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 180,
        requested_position=pos_bin,
        actual_position=pos_bin / 100.0,
        question_category=cat,
        question="Sample question?",
        answer_exact_match=em,
        answer_f1=em if f1 is None else f1,
    )


class TestV10ScalingStats(unittest.TestCase):
    def test_unbalanced_5_chunk_bins_excluded_from_interaction_slopes(self) -> None:
        rows = []
        idx = 0
        # 5 chunks: severely unbalanced bins mimicking 2-evidence geometry (0%: 4, 25%: 46, 50%: 20, 75%: 46, 100%: 4)
        for i in range(4):
            rows.append(_row(idx, case_id=f"c_{i}", ctx_len=5, pos_bin=0, em=0.0))
            idx += 1
        for i in range(46):
            rows.append(_row(idx, case_id=f"c_{i % 20}", ctx_len=5, pos_bin=25, em=0.7))
            idx += 1
        for i in range(20):
            rows.append(_row(idx, case_id=f"c_{i}", ctx_len=5, pos_bin=50, em=0.7))
            idx += 1
        for i in range(46):
            rows.append(_row(idx, case_id=f"c_{i % 20}", ctx_len=5, pos_bin=75, em=0.7))
            idx += 1
        for i in range(4):
            rows.append(_row(idx, case_id=f"c_{i}", ctx_len=5, pos_bin=100, em=1.0))
            idx += 1

        # 10, 20, 40 chunks: balanced 10/bin across 10 unique cases each
        for ctx_len, mid_em in ((10, 0.7), (20, 0.6), (40, 0.4)):
            for b in (0, 25, 50, 75, 100):
                target = mid_em if b == 50 else 0.8
                n_hit = int(round(target * 10))
                for i in range(10):
                    rows.append(_row(idx, case_id=f"c_{i}", ctx_len=ctx_len, pos_bin=b, em=1.0 if i < n_hit else 0.0))
                    idx += 1

        inter = compute_position_x_length_interaction(rows, strategy="baseline_order")
        self.assertEqual(inter["excluded_unbalanced_lengths"], [5])
        self.assertEqual(inter["balanced_context_lengths"], [10, 20, 40])
        # Gap grows monotonically on balanced lengths (0.1 -> 0.2 -> 0.4) => positive slope
        self.assertIsNotNone(inter["gap_slope_per_10_chunks"])
        assert inter["gap_slope_per_10_chunks"] is not None
        self.assertAlmostEqual(inter["gap_slope_per_10_chunks"], 0.1, places=4)
        # Every length with >=10 unique cases has a case-level 95% CI
        for entry in inter["by_context_length"]:
            self.assertIsNotNone(entry["mean_em_ci95"])
            self.assertIsNotNone(entry["mean_f1_ci95"])

    def test_paired_20_vs_40_context_length_comparison(self) -> None:
        rows = []
        idx = 0
        # 20 unique cases: at 20 chunks, cases 0..15 get 1.0 (0.80 EM);
        # at 40 chunks, cases 0..11 get 1.0 (0.60 EM) => exact Delta = -0.20 across 20 cases
        for i in range(20):
            cid = f"case_{i:02d}"
            for b in (0, 25, 50, 75, 100):
                rows.append(_row(idx, case_id=cid, ctx_len=20, pos_bin=b, em=1.0 if i < 16 else 0.0, f1=0.9 if i < 16 else 0.1))
                idx += 1
                rows.append(_row(idx, case_id=cid, ctx_len=40, pos_bin=b, em=1.0 if i < 12 else 0.0, f1=0.8 if i < 12 else 0.1))
                idx += 1

        paired = paired_context_length_comparison(rows, length_a=20, length_b=40, strategy="baseline_order")
        self.assertEqual(paired["n_cases"], 20)
        self.assertAlmostEqual(paired["mean_em_a"], 0.8)
        self.assertAlmostEqual(paired["mean_em_b"], 0.6)
        self.assertAlmostEqual(paired["mean_delta_em"], -0.2)
        self.assertEqual(paired["improved_cases_em"], 0)
        self.assertEqual(paired["degraded_cases_em"], 4)
        self.assertEqual(paired["tied_cases_em"], 16)
        self.assertIsNotNone(paired["delta_em_ci95"])
        assert paired["delta_em_ci95"] is not None
        self.assertLessEqual(paired["delta_em_ci95"][0], -0.2)
        self.assertGreaterEqual(paired["delta_em_ci95"][1], -0.2)

    def test_category_metrics_aggregate_by_unique_case_not_call_count(self) -> None:
        # Case A has 20 calls (all EM=1.0); Case B has 2 calls (all EM=0.0).
        # Call-level mean would be 20/22 = 0.909 (pseudoreplicated).
        # Case-level mean MUST be (1.0 + 0.0) / 2 = 0.500!
        rows = [_row(i, case_id="case_A", ctx_len=20, pos_bin=0, em=1.0, cat="comparison") for i in range(20)]
        rows += [_row(100 + i, case_id="case_B", ctx_len=20, pos_bin=0, em=0.0, cat="comparison") for i in range(2)]
        cats = compute_error_analysis_by_category(rows)
        self.assertEqual(len(cats), 1)
        self.assertEqual(cats[0]["n_unique_cases"], 2)
        self.assertEqual(cats[0]["completed_records"], 22)
        self.assertAlmostEqual(cats[0]["mean_em"], 0.5)
        self.assertIsNone(cats[0]["mean_em_ci95"])  # Suppressed since n_unique_cases=2 < 10


if __name__ == "__main__":
    unittest.main()
