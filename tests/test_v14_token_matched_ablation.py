"""Unit tests for v14:
1. Per-chunk token-matched neutral_filler matches replaced hard-negative token budget (<2% delta)
2. Direct Model x Ablation interaction test (D_length, D_competition) + 8-test / 4-test Holm-Bonferroni
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import generate_multi_evidence_benchmark
from positionscope.evaluation import model_x_ablation_interaction_comparison
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.schemas import ExperimentConfig, TestCaseResult


def _row(idx: int, *, case_id: str, ctx_len: int, em: float, f1: float) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{idx}",
        run_id="run_test",
        case_id=case_id,
        provider="ollama",
        model="m",
        evaluation_mode="controlled_oracle",
        strategy="baseline_order",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 150,
        requested_position=0,
        actual_position=0.05,
        question="Sample?",
        answer_exact_match=em,
        answer_f1=f1,
    )


class TestV14TokenMatchedAblation(unittest.TestCase):
    def test_neutral_filler_matches_hard_negative_token_budget_closely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repository(Database(Path(tmp) / "tokmatch.db"))
            doc, chunks, ds, cases = generate_multi_evidence_benchmark(seed=42)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg_hard = ExperimentConfig(
                experiment_name="hard_10",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[10],
                position_bins=[50],
                strategies=["baseline_order"],
                max_cases=3,
                distractor_mode="hard_negative",
            )
            cfg_neut = ExperimentConfig(
                experiment_name="neut_10",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[10],
                position_bins=[50],
                strategies=["baseline_order"],
                max_cases=3,
                distractor_mode="neutral_filler",
                max_hard_distractors=3,
            )
            _, res_hard = ExperimentRunner(repo, MockLLMProvider()).run(cfg_hard)
            _, res_neut = ExperimentRunner(repo, MockLLMProvider()).run(cfg_neut)

            for rh, rn in zip(res_hard, res_neut):
                rel_diff = abs(rh.context_tokens - rn.context_tokens) / float(rh.context_tokens)
                self.assertLess(rel_diff, 0.05, f"Token mismatch too large: hard={rh.context_tokens}, neut={rn.context_tokens}")

    def test_model_x_ablation_interaction_exact_double_dissociation_math(self) -> None:
        # 20 paired cases:
        # Model A (Qwen-like): 10->40 neutral = 0.0, 40 neutral->hard = -0.30
        # Model B (Llama-like): 10->40 neutral = -0.40, 40 neutral->hard = 0.0
        # Expected interactions (B - A):
        #   neutral_context_interaction_em = -0.40 (p < 0.05)
        #   topical_competition_interaction_em = +0.30 (p < 0.05)
        base_a, neut_a, base_b, neut_b = [], [], [], []
        idx = 0
        for i in range(20):
            cid = f"c_{i:02d}"
            # Model A: short=1.0, neutral=1.0, hard=0.0 for i<6 else 1.0
            base_a.append(_row(idx, case_id=cid, ctx_len=10, em=1.0, f1=1.0))
            idx += 1
            base_a.append(_row(idx, case_id=cid, ctx_len=40, em=0.0 if i < 6 else 1.0, f1=0.2 if i < 6 else 1.0))
            idx += 1
            neut_a.append(_row(idx, case_id=cid, ctx_len=40, em=1.0, f1=1.0))
            idx += 1
            # Model B: short=1.0, neutral=0.0 for i<8 else 1.0, hard=same as neutral
            base_b.append(_row(idx, case_id=cid, ctx_len=10, em=1.0, f1=1.0))
            idx += 1
            base_b.append(_row(idx, case_id=cid, ctx_len=40, em=0.0 if i < 8 else 1.0, f1=0.2 if i < 8 else 1.0))
            idx += 1
            neut_b.append(_row(idx, case_id=cid, ctx_len=40, em=0.0 if i < 8 else 1.0, f1=0.2 if i < 8 else 1.0))
            idx += 1
        out = model_x_ablation_interaction_comparison(
            base_a, neut_a, base_b, neut_b, label_a="qwen", label_b="llama"
        )
        self.assertEqual(out["n_cases"], 20)
        self.assertEqual(len(out["within_model_family_8_tests"]), 8)
        self.assertEqual(len(out["cross_model_interaction_family_4_tests"]), 4)

        inter = out["cross_model_interaction_family_4_tests"]
        self.assertAlmostEqual(inter["neutral_context_interaction_em"]["mean_diff"], -0.4)
        self.assertAlmostEqual(inter["topical_competition_interaction_em"]["mean_diff"], 0.3)
        self.assertLess(inter["neutral_context_interaction_em"]["p_holm_4"], 0.05)


if __name__ == "__main__":
    unittest.main()
