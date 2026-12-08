"""Unit tests for v21 prompt templates, three-way outcome audit, and unified clustered GEE."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from positionscope.datasets import generate_synthetic_benchmark
from positionscope.experiments import ExperimentRunner, build_qa_messages, compute_prompt_hash
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.schemas import ExperimentConfig
from positionscope.schemas.experiments import VALID_PROMPT_TEMPLATES


def _load_script_module(script_name: str):
    path = ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV21AuditTemplatesAndGEE(unittest.TestCase):
    def test_default_prompt_hash_unchanged_and_variants_distinct(self) -> None:
        self.assertEqual(compute_prompt_hash("default"), "3cf0327b1574dd39")
        hashes = {tpl: compute_prompt_hash(tpl) for tpl in VALID_PROMPT_TEMPLATES}
        self.assertEqual(len(set(hashes.values())), len(VALID_PROMPT_TEMPLATES))

        q_after = build_qa_messages("Who won?", "[Chunk ID: c1]\nAlice won.", prompt_template="json_q_after")
        self.assertLess(q_after[1]["content"].index("Document context:"), q_after[1]["content"].index("Question:"))

        q_sand = build_qa_messages("Who won?", "[Chunk ID: c1]\nAlice won.", prompt_template="json_q_sandwich")
        self.assertEqual(q_sand[1]["content"].count("Who won?"), 2)

        forced = build_qa_messages("Who won?", "[Chunk ID: c1]\nAlice won.", prompt_template="forced_answer")
        self.assertIn("Do NOT abstain", forced[1]["content"])

    def test_runner_executes_non_default_prompt_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Repository(Database(Path(tmp) / "test.db"))
            doc, chunks, dataset, cases = generate_synthetic_benchmark(num_cases=2)
            repo.save_document(doc, chunks)
            repo.save_dataset(dataset, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="v21_forced_test",
                dataset_id=dataset.dataset_id,
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0, 100],
                strategies=["baseline_order"],
                max_cases=2,
                prompt_template="forced_answer",
            )
            runner = ExperimentRunner(repo, MockLLMProvider())
            run_rec, results = runner.run(cfg)
            self.assertEqual(run_rec.prompt_hash, compute_prompt_hash("forced_answer"))
            self.assertEqual(len(results), 4)
            self.assertTrue(all(r.status == "completed" for r in results))

    def test_three_way_outcome_audit_and_forced_conversion(self) -> None:
        audit_mod = _load_script_module("audit_three_way_outcomes.py")
        base_rows = [
            {
                "case_id": "c1",
                "context_length_chunks": 40,
                "requested_position": 0,
                "question_category": "bridge_entity",
                "answer_exact_match": 1.0,
                "answer_f1": 1.0,
                "abstained": False,
                "predicted_answer": "Paris",
                "parse_status": "ok",
                "rendered_context": "[Chunk ID: a]\nhello\n\n[Chunk ID: b]\nworld",
            },
            {
                "case_id": "c2",
                "context_length_chunks": 40,
                "requested_position": 50,
                "question_category": "yes_no",
                "answer_exact_match": 0.0,
                "answer_f1": 0.0,
                "abstained": True,
                "predicted_answer": "I do not have enough information",
                "parse_status": "ok",
                "rendered_context": "[Chunk ID: a]\nhello",
            },
            {
                "case_id": "c3",
                "context_length_chunks": 40,
                "requested_position": 50,
                "question_category": "bridge_entity",
                "answer_exact_match": 0.0,
                "answer_f1": 0.2,
                "abstained": False,
                "predicted_answer": "Lyon",
                "parse_status": "ok",
                "rendered_context": "[Chunk ID: a]\nhello",
            },
            {
                "case_id": "c4",
                "context_length_chunks": 40,
                "requested_position": 100,
                "question_category": "bridge_entity",
                "answer_exact_match": 0.0,
                "answer_f1": 0.0,
                "abstained": False,
                "predicted_answer": "",
                "parse_status": "parse_error",
                "rendered_context": "[Chunk ID: a]\nhello",
            },
        ]
        summary = audit_mod.audit_run(base_rows, label="test_run")
        ov = summary["overall"]
        self.assertEqual(ov["correct_count"], 1)
        self.assertEqual(ov["abstain_count"], 1)
        self.assertEqual(ov["wrong_count"], 1)
        self.assertEqual(ov["parse_error_count"], 1)
        self.assertAlmostEqual(ov["em_given_answered"], 0.5, places=6)

        forced_rows = [dict(r) for r in base_rows]
        forced_rows[1]["abstained"] = False
        forced_rows[1]["predicted_answer"] = "yes"
        forced_rows[1]["answer_exact_match"] = 1.0
        forced_rows[1]["answer_f1"] = 1.0

        conv = audit_mod.compare_forced_answer_conversion(base_rows, forced_rows)
        self.assertEqual(conv["baseline_abstentions"], 1)
        self.assertAlmostEqual(conv["abstention_recovery_rate"], 1.0, places=6)

    def test_unified_clustered_gee_recovers_known_effects(self) -> None:
        gee_mod = _load_script_module("analyze_unified_gee.py")
        rng = np.random.default_rng(42)
        n_cases = 80
        records = []
        for i in range(n_cases):
            case_eff = rng.normal(0.0, 0.15)
            for model in ("qwen3.5:4b", "gemma3:4b"):
                for length, k in ((10, 8), (40, 8), (40, 38)):
                    for pos in (0, 50, 100):
                        is_long = 1.0 if length >= 40 else 0.0
                        is_gemma = 1.0 if model == "gemma3:4b" else 0.0
                        # True effect: gemma drops -0.20 on neutral expansion; qwen drops -0.02 per 10 hard negs
                        y = (
                            0.70
                            + case_eff
                            - 0.02 * (k / 10.0) * (1.0 - is_gemma)
                            - 0.20 * is_gemma * is_long
                            + rng.normal(0.0, 0.03)
                        )
                        records.append(
                            {
                                "case_id": f"c_{i:03d}",
                                "model": model,
                                "length": length,
                                "k": k,
                                "pos_bin": pos,
                                "em": float(y),
                                "f1": float(y),
                            }
                        )

        X, y_em, _, clusters, names = gee_mod.build_design_matrix(records, ref_model="qwen3.5:4b")
        res = gee_mod.fit_clustered_gee(y_em, X, clusters, names, corr="exchangeable")
        self.assertEqual(res["n_clusters"], n_cases)
        self.assertGreater(res["estimated_rho"], 0.3)

        by_term = {t["term"]: t for t in res["terms"]}
        gemma_long = by_term["model[gemma3:4b]:is_long_40"]
        self.assertAlmostEqual(gemma_long["estimate"], -0.20, delta=0.02)
        self.assertLess(gemma_long["p_value"], 1e-6)


if __name__ == "__main__":
    unittest.main()
