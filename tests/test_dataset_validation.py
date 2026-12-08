"""Unit tests for dataset import, quality validation, and context length constraints."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import (
    generate_synthetic_benchmark,
    import_csv,
    import_jsonl,
    validate_dataset,
)
from positionscope.experiments import plan_experiment
from positionscope.schemas import BenchmarkCase, ChunkRecord, ExperimentConfig


class TestDatasetValidation(unittest.TestCase):
    def test_catches_unknown_evidence_and_duplicate_case_ids(self) -> None:
        chunks = [
            ChunkRecord(
                chunk_id="c1",
                source_document_id="d1",
                source_filename="a.txt",
                chunk_index=0,
                text="Valid text",
                character_count=10,
                token_count=2,
            )
        ]
        cases = [
            BenchmarkCase(
                case_id="dup_1",
                question="Q1?",
                gold_answer="A1",
                evidence_ids=["c1"],
            ),
            BenchmarkCase(
                case_id="dup_1",
                question="Q2?",
                gold_answer="A2",
                evidence_ids=["missing_chunk"],
            ),
        ]
        report = validate_dataset("ds_bad", cases, chunks)
        self.assertFalse(report.is_valid)
        codes = {e.code for e in report.errors}
        self.assertIn("duplicate_case_id", codes)
        self.assertIn("unknown_evidence_id", codes)

    def test_rejects_impossible_context_length(self) -> None:
        _doc, chunks, _ds, cases = generate_synthetic_benchmark(num_cases=5, seed=42)
        # Request more chunks than exist in corpus
        cfg = ExperimentConfig(
            dataset_id="synthetic_v1",
            context_lengths=[999],
            position_bins=[0, 50],
            strategies=["baseline_order"],
            max_cases=2,
        )
        plan = plan_experiment(cfg, cases, chunks)
        self.assertFalse(plan.is_valid)
        self.assertTrue(any("available chunk" in e for e in plan.errors))

        # Request context length smaller than required evidence chunks
        multi_ev_case = BenchmarkCase(
            case_id="multi_1",
            question="Q?",
            gold_answer="A",
            evidence_ids=[chunks[0].chunk_id, chunks[1].chunk_id, chunks[2].chunk_id],
        )
        val = validate_dataset("ds_m", [multi_ev_case], chunks, requested_context_lengths=[2])
        self.assertFalse(val.is_valid)
        self.assertIn("context_shorter_than_evidence", {e.code for e in val.errors})

    def test_jsonl_and_csv_import_row_level_errors(self) -> None:
        bad_jsonl = (
            '{"case_id": "ok_1", "question": "Q?", "gold_answer": "A", "evidence_ids": ["c1"]}\n'
            '{"case_id": "bad_1", "question": "", "gold_answer": "A", "evidence_ids": []}\n'
            "{not valid json\n"
        )
        res = import_jsonl(bad_jsonl, dataset_id="imp_1")
        self.assertEqual(len(res.cases), 1)
        self.assertTrue(res.has_errors)
        codes = {e.code for e in res.errors}
        self.assertIn("missing_question", codes)
        self.assertIn("missing_evidence_ids", codes)
        self.assertIn("invalid_json", codes)

        csv_text = (
            "case_id,question,gold_answer,answer_aliases,evidence_ids\n"
            "c1,What is X?,42,forty-two|42.0,chunk_1\n"
        )
        csv_res = import_csv(csv_text, dataset_id="imp_csv")
        self.assertFalse(csv_res.has_errors)
        self.assertEqual(len(csv_res.cases), 1)
        self.assertEqual(csv_res.cases[0].answer_aliases, ["forty-two", "42.0"])


if __name__ == "__main__":
    unittest.main()
