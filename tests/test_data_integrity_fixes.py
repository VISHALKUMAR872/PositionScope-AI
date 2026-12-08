"""Unit tests verifying v8 data-integrity, statistical, and parsing fixes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.evaluation import (
    compute_position_bias_summary,
    exact_match,
    paired_condition_comparison,
    token_f1,
)
from positionscope.experiments.parser import parse_qa_response
from positionscope.experiments.planner import positions_for_strategy
from positionscope.reporting import generate_pdf_report_bytes
from positionscope.schemas import ExperimentConfig, ExperimentRunRecord, TestCaseResult


def _make_result(
    idx: int,
    *,
    case_id: str,
    strategy: str = "baseline_order",
    req_pos: int | None = 0,
    actual_pos: float | None = 0.05,
    em: float = 1.0,
    f1: float = 1.0,
) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"res_{idx}",
        run_id="run_test",
        case_id=case_id,
        provider="mock",
        model="test-model",
        evaluation_mode="controlled_oracle",
        strategy=strategy,
        context_length_chunks=20,
        context_tokens=3000,
        requested_position=req_pos,
        actual_position=actual_pos,
        question="Sample question?",
        answer_exact_match=em,
        answer_f1=f1,
    )


class TestDataIntegrityFixes(unittest.TestCase):
    def test_balanced_edge_runs_once_per_case_without_duplicating_0_and_100(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="no_dup_balanced_edge",
            dataset_id="hotpotqa_test",
            evaluation_mode="controlled_oracle",
            position_bins=[0, 25, 50, 75, 100],
            strategies=["baseline_order", "balanced_edge"],
            edge_single_evidence_side="beginning",
        )
        self.assertEqual(positions_for_strategy(cfg, "balanced_edge"), [0])

        cfg_end = ExperimentConfig(
            experiment_name="no_dup_balanced_edge_end",
            dataset_id="hotpotqa_test",
            evaluation_mode="controlled_oracle",
            position_bins=[0, 25, 50, 75, 100],
            strategies=["balanced_edge"],
            edge_single_evidence_side="end",
        )
        self.assertEqual(positions_for_strategy(cfg_end, "balanced_edge"), [100])

    def test_pooled_position_summary_excludes_balanced_edge_midpoint_contamination(self) -> None:
        rows = []
        # 5 baseline rows at 0%, 5 at 50%, 5 at 100%
        for i in range(5):
            rows.append(_make_result(i, case_id=f"c_{i}", strategy="baseline_order", req_pos=0, actual_pos=0.05, em=1.0))
            rows.append(_make_result(10 + i, case_id=f"c_{i}", strategy="baseline_order", req_pos=50, actual_pos=0.50, em=0.0))
            rows.append(_make_result(20 + i, case_id=f"c_{i}", strategy="baseline_order", req_pos=100, actual_pos=0.95, em=1.0))
            # balanced_edge dual-end rows have midpoint actual_position ~ 0.50 and em=1.0
            rows.append(_make_result(30 + i, case_id=f"c_{i}", strategy="balanced_edge", req_pos=0, actual_pos=0.50, em=1.0))

        pooled = compute_position_bias_summary(rows)
        self.assertEqual(pooled["excluded_strategies"], ["balanced_edge"])
        self.assertEqual(pooled["counts_by_bin"][50], 5)
        self.assertAlmostEqual(pooled["em_by_bin"][50], 0.0)
        self.assertAlmostEqual(pooled["edge_to_middle_gap_em"], 1.0)

        # Single-strategy balanced_edge call still summarizes balanced_edge itself
        be_only = compute_position_bias_summary([r for r in rows if r.strategy == "balanced_edge"])
        self.assertEqual(be_only["excluded_strategies"], [])
        self.assertEqual(be_only["counts_by_bin"][50], 5)
        self.assertAlmostEqual(be_only["em_by_bin"][50], 1.0)

    def test_sparse_bins_suppress_gap_and_position_range(self) -> None:
        # Mimic random_order sparse bins: 0% has n=2, 50% has n=10, 100% has n=1
        rows = []
        for i in range(2):
            rows.append(_make_result(i, case_id=f"c0_{i}", strategy="random_order", req_pos=None, actual_pos=0.05, em=0.0))
        for i in range(10):
            rows.append(_make_result(10 + i, case_id=f"c50_{i}", strategy="random_order", req_pos=None, actual_pos=0.50, em=0.4))
        rows.append(_make_result(99, case_id="c100_0", strategy="random_order", req_pos=None, actual_pos=0.95, em=1.0))

        summary = compute_position_bias_summary(rows)
        self.assertIsNone(summary["edge_to_middle_gap_em"])
        self.assertIsNone(summary["position_range_em"])

    def test_paired_comparison_aggregates_to_case_level_without_double_counting(self) -> None:
        # 12 unique cases: balanced_edge has 2 rows per case (old duplicated data),
        # baseline_order has 5 rows per case. Effective paired n MUST be 12, not 24!
        be_rows = []
        base_rows = []
        idx = 0
        for i in range(12):
            cid = f"case_{i:02d}"
            for p in (0, 100):
                be_rows.append(_make_result(idx, case_id=cid, strategy="balanced_edge", req_pos=p, actual_pos=0.5, em=1.0 if i < 8 else 0.0, f1=0.9 if i < 8 else 0.1))
                idx += 1
            for p in (0, 25, 50, 75, 100):
                base_rows.append(_make_result(idx, case_id=cid, strategy="baseline_order", req_pos=p, actual_pos=p / 100.0, em=1.0 if i < 4 else 0.0, f1=0.8 if i < 4 else 0.2))
                idx += 1

        comp = paired_condition_comparison(be_rows, base_rows, label_a="balanced_edge", label_b="baseline_order")
        self.assertEqual(comp["n_paired"], 12)
        self.assertEqual(comp["pairing_mode"], "case_mean_by_context_length")
        self.assertEqual(comp["em_test"], "paired_permutation")

    def test_truncated_json_answer_recovery(self) -> None:
        raw = '{"answer": "South Korea", "evidence_ids": ["hp_chunk_001", "hp_chunk_001", "hp_chunk_002", "hp_chunk_'
        parsed = parse_qa_response(raw)
        self.assertEqual(parsed.parse_status, "truncated_recovered")
        self.assertEqual(parsed.answer, "South Korea")
        self.assertEqual(parsed.evidence_ids, ["hp_chunk_001", "hp_chunk_002"])
        self.assertFalse(parsed.abstained)

        # Unclosed answer string must NOT be fabricated
        broken = '{"answer": "South Kor'
        self.assertEqual(parse_qa_response(broken).parse_status, "parse_error")

        # Non-JSON prose must still fail cleanly
        prose = 'The answer is South Korea.'
        self.assertEqual(parse_qa_response(prose).parse_status, "parse_error")

    def test_boolean_true_false_normalization_for_yes_no_gold(self) -> None:
        self.assertEqual(exact_match("true", "yes"), 1.0)
        self.assertEqual(exact_match("True", "yes"), 1.0)
        self.assertEqual(exact_match("false", "no"), 1.0)
        self.assertEqual(exact_match("true", "no"), 0.0)
        self.assertEqual(token_f1("true", "yes"), 1.0)
        self.assertEqual(token_f1("false", "no"), 1.0)
        # Non-yes/no gold answers must remain unaffected
        self.assertEqual(exact_match("true", "True Grit"), 0.0)

    def test_pdf_report_uses_case_clustered_ci(self) -> None:
        run = ExperimentRunRecord(
            run_id="run_ci_test",
            experiment_name="ci_check",
            dataset_id="hotpotqa_test",
            evaluation_mode="controlled_oracle",
            provider="ollama",
            model="llama3.2:3b",
            status="completed",
            created_at="2026-11-30T12:00:00Z",
        )
        # 5 unique cases × 5 positions = 25 rows; call-level n=25 >= 10,
        # but case-clustered n_cases=5 < 10 so CI must be suppressed without error!
        rows = [
            _make_result(i * 5 + j, case_id=f"c_{i}", strategy="baseline_order", req_pos=p, actual_pos=p / 100.0, em=1.0 if i < 3 else 0.0)
            for i in range(5)
            for j, p in enumerate((0, 25, 50, 75, 100))
        ]
        pdf_bytes = generate_pdf_report_bytes(run, rows)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 1000)


if __name__ == "__main__":
    unittest.main()
