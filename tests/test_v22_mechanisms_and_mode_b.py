"""Unit tests for v22 distractor-copy analysis, Mode B optimal-k decomposition, and human audit."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestV22MechanismsAndModeB(unittest.TestCase):
    def test_distractor_copy_classification(self) -> None:
        mod = _load_script("analyze_distractor_copy.py")
        rendered = (
            "[Chunk ID: gold_1 | Position: 1]\nThe capital of France is Paris.\n\n"
            "[Chunk ID: dist_1 | Position: 2]\nLyon is a major city in Auvergne-Rhone-Alpes.\n\n"
            "[Chunk ID: neutral_filler_001 | Position: 3]\nArchival log entry 8842 recorded in Geneva."
        )
        self.assertEqual(
            mod.classify_wrong_answer_source("Lyon", rendered, ["gold_1"], answer_exact_match=0.0),
            "distractor_copy",
        )
        self.assertEqual(
            mod.classify_wrong_answer_source("France", rendered, ["gold_1"], answer_exact_match=0.0),
            "gold_wrong_span",
        )
        self.assertEqual(
            mod.classify_wrong_answer_source("Geneva", rendered, ["gold_1"], answer_exact_match=0.0),
            "neutral_filler_copy",
        )
        self.assertEqual(
            mod.classify_wrong_answer_source("Tokyo", rendered, ["gold_1"], answer_exact_match=0.0),
            "parametric_or_ungrounded",
        )
        self.assertEqual(
            mod.classify_wrong_answer_source("Paris", rendered, ["gold_1"], answer_exact_match=1.0),
            "correct",
        )

    def test_mode_b_optimal_k_decomposition(self) -> None:
        mod = _load_script("analyze_optimal_k.py")
        rows = []
        for i in range(20):
            cid = f"c_{i:02d}"
            # k=5: high retrieval (0.9) and high reader accuracy (0.8)
            rows.append(
                {
                    "case_id": cid,
                    "status": "completed",
                    "context_length_chunks": 5,
                    "retrieval_recall_at_k": 1.0 if i < 18 else 0.5,
                    "answer_exact_match": 1.0 if i < 16 else 0.0,
                    "answer_f1": 1.0 if i < 16 else 0.1,
                }
            )
            # k=40: 100% retrieval but severe reader degradation (0.3)
            rows.append(
                {
                    "case_id": cid,
                    "status": "completed",
                    "context_length_chunks": 40,
                    "retrieval_recall_at_k": 1.0,
                    "answer_exact_match": 1.0 if i < 6 else 0.0,
                    "answer_f1": 1.0 if i < 6 else 0.1,
                }
            )

        dec = mod.decompose_mode_b_run(rows, n_bootstrap=500, seed=42)
        self.assertEqual(dec["optimal_k_em"], 5)
        self.assertEqual(dec["optimal_k_f1"], 5)
        self.assertAlmostEqual(dec["by_k"]["5"]["p_both_gold_retrieved"], 0.9, places=4)
        self.assertAlmostEqual(dec["by_k"]["40"]["p_both_gold_retrieved"], 1.0, places=4)
        self.assertGreater(dec["by_k"]["5"]["em_given_both_gold"], dec["by_k"]["40"]["em_given_both_gold"])
        self.assertGreater(dec["optimal_vs_max_k_f1"]["mean_f1_diff"], 0.4)

    def test_human_audit_stratified_export_and_kappa(self) -> None:
        mod = _load_script("human_audit.py")
        pool = []
        for m in ("qwen", "gemma"):
            for i in range(30):
                pool.append(
                    {
                        "run_id": "r1",
                        "model": m,
                        "case_id": f"{m}_{i}",
                        "context_length_chunks": 40,
                        "requested_position": 50,
                        "question": f"Q{i}?",
                        "gold_answer": "Paris",
                        "predicted_answer": "Paris" if i < 10 else ("not enough information" if i < 20 else "Lyon"),
                        "answer_exact_match": 1.0 if i < 10 else 0.0,
                        "answer_f1": 1.0 if i < 10 else 0.0,
                        "abstained": 10 <= i < 20,
                    }
                )
        blind, key = mod.build_stratified_audit_sample(pool, n_total=30, seed=42)
        self.assertEqual(len(blind), 30)
        self.assertEqual(len(key), 30)

        # Perfect annotator agreement
        annotated = []
        for b, k in zip(blind, key):
            row = dict(b)
            c = 1 if k["auto_em"] >= 1.0 else 0
            ab = 1 if k["auto_outcome"] == "abstain" else 0
            row["annotator_1_correct"] = str(c)
            row["annotator_2_correct"] = str(c)
            row["annotator_1_abstain"] = str(ab)
            row["annotator_2_abstain"] = str(ab)
            annotated.append(row)

        scores = mod.score_annotated_audit(annotated, key)
        self.assertEqual(scores["correctness_cohens_kappa"], 1.0)
        self.assertEqual(scores["abstention_cohens_kappa"], 1.0)
        self.assertEqual(scores["auto_em_vs_human_kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
