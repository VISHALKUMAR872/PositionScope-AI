"""Unit and integration tests for optional enhancements: dense/hybrid retrieval, reranker, multi-evidence, stats, and PDF export."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import generate_multi_evidence_benchmark, validate_dataset
from positionscope.evaluation import (
    bootstrap_mean_ci,
    mcnemar_exact_p_value,
    paired_condition_comparison,
    paired_permutation_p_value,
)
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.reporting import generate_pdf_report_bytes
from positionscope.retrieval import DenseRetriever, HybridRetriever, PassageReranker
from positionscope.schemas import ExperimentConfig, TestCaseResult


class TestOptionalEnhancements(unittest.TestCase):
    def test_dense_hybrid_and_reranker_retrieve_relevant_evidence(self) -> None:
        _doc, chunks, _ds, cases = generate_multi_evidence_benchmark(seed=42)
        case = cases[0]
        dense = DenseRetriever(chunks)
        hybrid = HybridRetriever(chunks)
        reranker = PassageReranker()

        dense_hits = dense.retrieve(case.question, top_k=5)
        hybrid_hits = hybrid.retrieve(case.question, top_k=5)
        reranked = reranker.rerank(case.question, hybrid_hits, top_k=5)

        self.assertEqual(len(dense_hits), 5)
        self.assertEqual(len(hybrid_hits), 5)
        self.assertEqual(len(reranked), 5)
        # At least one of the two gold evidence chunks should appear in top 5
        hybrid_ids = {h.chunk.chunk_id for h in hybrid_hits}
        self.assertTrue(bool(hybrid_ids & set(case.evidence_ids)))

    def test_multi_evidence_benchmark_validates_and_runs_balanced_edge(self) -> None:
        doc, chunks, ds, cases = generate_multi_evidence_benchmark(seed=42)
        self.assertEqual(len(cases), 5)
        self.assertTrue(all(len(c.evidence_ids) == 2 for c in cases))
        val = validate_dataset(ds.dataset_id, cases, chunks, requested_context_lengths=[5, 10])
        self.assertTrue(val.is_valid)

        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(Path(tmpdir) / "multi.db")
            repo = Repository(db)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="multi_hybrid_rerank_test",
                dataset_id=ds.dataset_id,
                evaluation_mode="end_to_end_rag",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0],
                strategies=["baseline_order", "balanced_edge"],
                retrieval_method="hybrid",
                use_reranker=True,
                max_cases=3,
            )
            runner = ExperimentRunner(repo, MockLLMProvider())
            run_rec, results = runner.run(cfg)
            self.assertEqual(run_rec.status, "completed")
            self.assertEqual(len(results), 6)

            # Generate PDF report and verify valid PDF header
            pdf_bytes = generate_pdf_report_bytes(run_rec, results)
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_bytes), 1000)

    def test_paired_statistics_and_bootstrap_ci(self) -> None:
        ci = bootstrap_mean_ci([1.0, 1.0, 0.0, 1.0, 0.0], seed=42, min_samples=5)
        self.assertIsNotNone(ci)
        assert ci is not None
        self.assertLessEqual(ci[0], 0.6)
        self.assertGreaterEqual(ci[1], 0.6)

        # McNemar exact: 8 vs 0 discordant pairs -> p = 2 / 256 = 0.0078125
        self.assertAlmostEqual(mcnemar_exact_p_value(8, 0), 0.007812, places=5)
        self.assertEqual(mcnemar_exact_p_value(0, 0), 1.0)

        p_perm = paired_permutation_p_value([0.5, 0.4, 0.6, 0.5, 0.5, 0.4], seed=42)
        self.assertLess(p_perm, 0.05)

        grp_a = [
            TestCaseResult(
                result_id=f"a_{i}",
                run_id="r1",
                case_id=f"c_{i}",
                provider="mock",
                model="m1",
                evaluation_mode="controlled_oracle",
                strategy="baseline_order",
                context_length_chunks=5,
                context_tokens=300,
                requested_position=50,
                question="q?",
                answer_exact_match=0.0,
                answer_f1=0.2,
            )
            for i in range(8)
        ]
        grp_b = [
            TestCaseResult(
                result_id=f"b_{i}",
                run_id="r1",
                case_id=f"c_{i}",
                provider="mock",
                model="m1",
                evaluation_mode="controlled_oracle",
                strategy="balanced_edge",
                context_length_chunks=5,
                context_tokens=300,
                requested_position=50,
                question="q?",
                answer_exact_match=1.0,
                answer_f1=0.95,
            )
            for i in range(8)
        ]
        comp = paired_condition_comparison(grp_a, grp_b, label_a="baseline", label_b="edge")
        self.assertEqual(comp["n_paired"], 8)
        self.assertAlmostEqual(comp["delta_em_b_minus_a"], 1.0)
        self.assertLess(comp["em_p_value"], 0.01)
        self.assertLess(comp["f1_p_value"], 0.01)


if __name__ == "__main__":
    unittest.main()
