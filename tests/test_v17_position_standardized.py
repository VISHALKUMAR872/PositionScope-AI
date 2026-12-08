"""Unit tests for v17: per-bin case-clustered CIs and position-standardized ablation interaction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.evaluation import (
    compute_position_bias_summary,
    position_standardized_ablation_interaction,
)
from positionscope.schemas import TestCaseResult


def _row(idx: int, *, case_id: str, ctx_len: int, req_pos: int, act_pos: float, em: float, f1: float) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{idx}",
        run_id="run_v17",
        case_id=case_id,
        provider="ollama",
        model="m",
        evaluation_mode="controlled_oracle",
        strategy="baseline_order",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 150,
        requested_position=req_pos,
        actual_position=act_pos,
        question="q?",
        answer_exact_match=em,
        answer_f1=f1,
    )


class TestV17PositionStandardized(unittest.TestCase):
    def test_five_bin_summary_includes_case_clustered_cis(self) -> None:
        rows = []
        idx = 0
        for b in (0, 25, 50, 75, 100):
            for i in range(12):
                rows.append(_row(idx, case_id=f"c_{i}", ctx_len=40, req_pos=b, act_pos=b / 100.0, em=1.0 if i < 8 else 0.0, f1=0.9 if i < 8 else 0.1))
                idx += 1
        ps = compute_position_bias_summary(rows)
        for b in (0, 25, 50, 75, 100):
            self.assertIsNotNone(ps["em_ci95_by_bin"][b])
            self.assertIsNotNone(ps["f1_ci95_by_bin"][b])

    def test_position_standardized_interaction_filters_edges_and_strict_matches(self) -> None:
        base_a, neut_a, base_b, neut_b = [], [], [], []
        idx = 0
        for i in range(15):
            cid = f"c_{i:02d}"
            # Edge bin 0%: large pos shift (0.10 vs 0.02 = 0.08 > 0.03)
            # Interior bin 50%: exact pos match (0.50 vs 0.50 = 0.00 <= 0.03)
            for req, act_10, act_40 in ((0, 0.10, 0.02), (50, 0.50, 0.50)):
                base_a.append(_row(idx, case_id=cid, ctx_len=10, req_pos=req, act_pos=act_10, em=1.0, f1=1.0))
                idx += 1
                neut_a.append(_row(idx, case_id=cid, ctx_len=40, req_pos=req, act_pos=act_40, em=1.0, f1=1.0))
                idx += 1
                base_b.append(_row(idx, case_id=cid, ctx_len=10, req_pos=req, act_pos=act_10, em=1.0, f1=1.0))
                idx += 1
                neut_b.append(_row(idx, case_id=cid, ctx_len=40, req_pos=req, act_pos=act_40, em=0.0 if i < 9 else 1.0, f1=0.2 if i < 9 else 1.0))
                idx += 1
        res = position_standardized_ablation_interaction(base_a, neut_a, base_b, neut_b, max_actual_pos_diff=0.03)
        self.assertEqual(res["strict_position_matched"]["n_conditions"], 15)
        self.assertAlmostEqual(res["strict_position_matched"]["mean_abs_pos_diff"], 0.0)
        self.assertAlmostEqual(res["strict_position_matched"]["did_em_b_minus_a"], -0.6)
        self.assertLess(res["strict_position_matched"]["did_em_p_value"], 0.01)
        self.assertEqual(res["interior_bins_25_50_75"]["n_conditions"], 15)


if __name__ == "__main__":
    unittest.main()
