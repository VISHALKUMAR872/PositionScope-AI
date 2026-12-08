"""Tests for bounded concurrency equivalence, crash-safe resume, index cache, and CI suppression."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import generate_synthetic_benchmark
from positionscope.evaluation import (
    bootstrap_mean_ci,
    clustered_bootstrap_mean_ci,
    holm_bonferroni,
    paired_condition_comparison,
)
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.retrieval import BM25Retriever, load_or_build_index
from positionscope.schemas import ExperimentConfig, TestCaseResult


class TestConcurrencyResumeAndStats(unittest.TestCase):
    def test_bounded_concurrency_matches_sequential_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repository(Database(Path(tmp) / "conc.db"))
            doc, chunks, ds, cases = generate_synthetic_benchmark(num_cases=5, seed=42)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            base_kwargs = dict(
                experiment_name="conc_test",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0, 50, 100],
                strategies=["baseline_order", "balanced_edge"],
                max_cases=4,
                random_seed=42,
            )
            seq_run, seq_res = ExperimentRunner(repo, MockLLMProvider()).run(
                ExperimentConfig(**base_kwargs, max_workers=1)
            )
            par_run, par_res = ExperimentRunner(repo, MockLLMProvider()).run(
                ExperimentConfig(**base_kwargs, max_workers=4)
            )

            self.assertEqual(seq_run.status, "completed")
            self.assertEqual(par_run.status, "completed")
            self.assertEqual(len(seq_res), len(par_res))

            seq_sig = [(r.case_id, r.strategy, r.requested_position, r.predicted_answer, r.answer_exact_match) for r in seq_res]
            par_sig = [(r.case_id, r.strategy, r.requested_position, r.predicted_answer, r.answer_exact_match) for r in par_res]
            self.assertEqual(seq_sig, par_sig)

            # Verify lightweight non-blob read returns identical rows with None blobs
            lite = repo.get_results_for_run(seq_run.run_id, include_blobs=False)
            self.assertEqual(len(lite), len(seq_res))
            self.assertTrue(all(r.rendered_context is None and r.raw_response is None for r in lite))

    def test_cancel_and_resume_skips_completed_conditions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repository(Database(Path(tmp) / "resume.db"))
            doc, chunks, ds, cases = generate_synthetic_benchmark(num_cases=4, seed=42)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="resume_test",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0, 50],
                strategies=["baseline_order"],
                max_cases=4,
                random_seed=42,
            )
            # Cancel after 3 of 8 conditions
            seen = {"n": 0}
            def _progress(done: int, total: int, res) -> None:
                seen["n"] = done

            first_run, first_res = ExperimentRunner(repo, MockLLMProvider()).run(
                cfg,
                on_progress=_progress,
                should_cancel=lambda: seen["n"] >= 3,
            )
            self.assertEqual(first_run.status, "cancelled")
            self.assertEqual(len(first_res), 3)

            # Resume same run_id -> should execute only the remaining 5 conditions
            resumed_prov = MockLLMProvider()
            resumed_run, all_res = ExperimentRunner(repo, resumed_prov).run(
                cfg, resume_run_id=first_run.run_id
            )
            self.assertEqual(resumed_run.status, "completed")
            self.assertEqual(len(all_res), 8)
            self.assertEqual(resumed_prov._call_counter, 5)

    def test_persistent_index_cache_hit(self) -> None:
        _, chunks, _, _ = generate_synthetic_benchmark(num_cases=5, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "indexes"
            ret1, hit1 = load_or_build_index(
                method="bm25", chunks=chunks, builder=lambda: BM25Retriever(chunks), cache_dir=cache_dir
            )
            ret2, hit2 = load_or_build_index(
                method="bm25", chunks=chunks, builder=lambda: BM25Retriever(chunks), cache_dir=cache_dir
            )
            self.assertFalse(hit1)
            self.assertTrue(hit2)
            self.assertEqual(
                [h.chunk.chunk_id for h in ret1.retrieve("minimum attendance", top_k=3)],
                [h.chunk.chunk_id for h in ret2.retrieve("minimum attendance", top_k=3)],
            )

    def test_ci_suppression_clustered_bootstrap_and_holm_bonferroni(self) -> None:
        # Degenerate small sample (n=4 < 10) must suppress CI
        self.assertIsNone(bootstrap_mean_ci([1.0, 1.0, 1.0, 1.0]))
        # Sufficient sample (n=12 >= 10) returns valid CI
        ci = bootstrap_mean_ci([1.0] * 9 + [0.0] * 3)
        self.assertIsNotNone(ci)

        # Holm-Bonferroni adjustment
        adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
        self.assertEqual(adj, [0.04, 0.09, 0.09, 0.2])

        # Clustered bootstrap on 10 cases
        rows = [
            TestCaseResult(
                result_id=f"r_{i}_{p}",
                run_id="r1",
                case_id=f"c_{i}",
                provider="mock",
                model="m",
                evaluation_mode="controlled_oracle",
                strategy="baseline_order",
                context_length_chunks=5,
                context_tokens=200,
                requested_position=p,
                question="q?",
                answer_exact_match=1.0 if i < 7 else 0.0,
                answer_f1=1.0 if i < 7 else 0.0,
            )
            for i in range(10)
            for p in (0, 50)
        ]
        cl_ci = clustered_bootstrap_mean_ci(rows)
        self.assertIsNotNone(cl_ci)

        # Paired comparison with n=4 suppresses CIs
        small_comp = paired_condition_comparison(rows[:4], rows[:4])
        self.assertTrue(small_comp["ci_suppressed"])
        self.assertIsNone(small_comp["delta_em_ci95"])


if __name__ == "__main__":
    unittest.main()
