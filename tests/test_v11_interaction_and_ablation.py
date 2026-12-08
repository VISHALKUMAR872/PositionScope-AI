"""Unit and integration tests for v11:
1. Model x Context-Length Difference-in-Differences (D_i) with 95% case-level bootstrap CI
2. Context-Length vs Distractor-Count ablation (neutral_filler & low_relevance_padding)
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import generate_multi_evidence_benchmark
from positionscope.evaluation import model_x_length_interaction_comparison
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.schemas import ExperimentConfig, TestCaseResult


def _make_row(idx: int, *, model: str, case_id: str, ctx_len: int, em: float, f1: float) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{model}_{idx}",
        run_id=f"run_{model}",
        case_id=case_id,
        provider="ollama",
        model=model,
        evaluation_mode="controlled_oracle",
        strategy="baseline_order",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 180,
        requested_position=0,
        actual_position=0.05,
        question="Sample question?",
        answer_exact_match=em,
        answer_f1=f1,
    )


class TestV11InteractionAndAblation(unittest.TestCase):
    def test_model_x_length_did_interaction_exact_math_and_ci(self) -> None:
        # 20 paired cases:
        # Model A (Qwen-like): 20->40 drops only on 2 cases (-0.10 EM)
        # Model B (Llama-like): 20->40 drops on 10 cases (-0.50 EM)
        # Expected DiD D = (-0.50) - (-0.10) = -0.40, CI strictly below 0, p < 0.05
        rows_a = []
        rows_b = []
        for i in range(20):
            cid = f"case_{i:02d}"
            rows_a.append(_make_row(i * 2, model="qwen", case_id=cid, ctx_len=20, em=1.0, f1=1.0))
            rows_a.append(_make_row(i * 2 + 1, model="qwen", case_id=cid, ctx_len=40, em=0.0 if i < 2 else 1.0, f1=0.2 if i < 2 else 1.0))

            rows_b.append(_make_row(i * 2, model="llama", case_id=cid, ctx_len=20, em=1.0, f1=1.0))
            rows_b.append(_make_row(i * 2 + 1, model="llama", case_id=cid, ctx_len=40, em=0.0 if i < 10 else 1.0, f1=0.2 if i < 10 else 1.0))

        did = model_x_length_interaction_comparison(
            rows_a, rows_b, length_a=20, length_b=40, label_a="qwen3.5:4b", label_b="llama3.2:3b"
        )
        self.assertEqual(did["n_cases"], 20)
        self.assertAlmostEqual(did["delta_em_model_a"], -0.1)
        self.assertAlmostEqual(did["delta_em_model_b"], -0.5)
        self.assertAlmostEqual(did["did_em_b_minus_a"], -0.4)
        self.assertIsNotNone(did["did_em_ci95"])
        assert did["did_em_ci95"] is not None
        self.assertLess(did["did_em_ci95"][1], 0.0)
        self.assertLess(did["did_em_p_value"], 0.05)

    def test_neutral_filler_ablation_caps_hard_distractors_and_pads_to_target_length(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repository(Database(Path(tmp) / "ablation.db"))
            doc, chunks, ds, cases = generate_multi_evidence_benchmark(seed=42)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="neutral_filler_ablation",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[10],
                position_bins=[0, 50],
                strategies=["baseline_order"],
                max_cases=2,
                distractor_mode="neutral_filler",
                max_hard_distractors=3,
            )
            run_rec, results = ExperimentRunner(repo, MockLLMProvider()).run(cfg)
            self.assertEqual(run_rec.status, "completed")
            self.assertEqual(len(results), 4)
            for r in results:
                self.assertEqual(r.context_length_chunks, 10)
                filler_ids = [cid for cid in r.context_chunk_ids if cid.startswith("filler_")]
                # 2 gold evidence + 3 hard distractors + 5 neutral filler = 10 chunks
                self.assertEqual(len(filler_ids), 5)
                self.assertEqual(r.metadata["distractor_mode"], "neutral_filler")
                self.assertEqual(r.metadata["max_hard_distractors"], 3)

    def test_low_relevance_padding_ablation_runs_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repository(Database(Path(tmp) / "lowrel.db"))
            doc, chunks, ds, cases = generate_multi_evidence_benchmark(seed=42)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="low_rel_ablation",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[10],
                position_bins=[50],
                strategies=["baseline_order"],
                max_cases=2,
                distractor_mode="low_relevance_padding",
            )
            run_rec, results = ExperimentRunner(repo, MockLLMProvider()).run(cfg)
            self.assertEqual(run_rec.status, "completed")
            self.assertEqual(len(results), 2)
            for r in results:
                self.assertEqual(r.context_length_chunks, 10)
                self.assertEqual(r.metadata["distractor_mode"], "low_relevance_padding")


if __name__ == "__main__":
    unittest.main()
