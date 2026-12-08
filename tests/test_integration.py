"""End-to-end integration tests covering ingestion, import, controlled, RAG, hierarchical, and export."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.datasets import generate_synthetic_benchmark, import_jsonl
from positionscope.evaluation import summarize_failure_breakdown
from positionscope.experiments import ExperimentRunner
from positionscope.ingestion import ingest_document_bytes
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider
from positionscope.reporting import results_to_csv_string, results_to_json_string
from positionscope.schemas import DatasetRecord, ExperimentConfig


class TestEndToEndIntegration(unittest.TestCase):
    def test_ingest_txt_import_jsonl_and_run_full_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db = Database(tmp / "integration.db")
            repo = Repository(db)

            # 1. Ingest sample TXT document
            sample_txt = (
                Path(__file__).resolve().parents[1]
                / "data"
                / "sample_documents"
                / "university_policy.txt"
            )
            doc_rec, doc_chunks, full_text = ingest_document_bytes(
                sample_txt.name,
                sample_txt.read_bytes(),
                uploads_dir=tmp / "uploads",
                chunk_size=120,
                chunk_overlap=20,
            )
            self.assertGreaterEqual(len(doc_chunks), 1)
            self.assertIn("75%", full_text)
            repo.save_document(doc_rec, doc_chunks)

            # 2. Import custom JSONL referencing ingested chunk
            jsonl_content = json.dumps(
                {
                    "case_id": "custom_001",
                    "question": "What is the minimum attendance requirement for undergraduate laboratory courses?",
                    "gold_answer": "75%",
                    "answer_aliases": ["75 percent"],
                    "evidence_ids": [doc_chunks[0].chunk_id],
                    "distractor_ids": [],
                    "domain": "university_policy",
                    "difficulty": "easy",
                }
            )
            imp = import_jsonl(jsonl_content, dataset_id="custom_txt_ds")
            self.assertFalse(imp.has_errors)
            repo.save_dataset(
                DatasetRecord(
                    dataset_id="custom_txt_ds",
                    name="Custom TXT Dataset",
                    source_type="imported",
                    case_count=len(imp.cases),
                    chunk_count=len(doc_chunks),
                ),
                imp.cases,
                [c.chunk_id for c in doc_chunks],
            )

            # 3. Seed synthetic benchmark and run Controlled + Hierarchical experiment
            s_doc, s_chunks, s_ds, s_cases = generate_synthetic_benchmark(
                dataset_id="synthetic_v1", num_cases=5, seed=42
            )
            repo.save_document(s_doc, s_chunks)
            repo.save_dataset(s_ds, s_cases, [c.chunk_id for c in s_chunks])

            ctrl_cfg = ExperimentConfig(
                experiment_name="integration_controlled",
                dataset_id="synthetic_v1",
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0, 50, 100],
                strategies=["baseline_order", "balanced_edge", "hierarchical"],
                max_cases=3,
                random_seed=42,
            )
            runner = ExperimentRunner(repo, MockLLMProvider())
            ctrl_run, ctrl_results = runner.run(ctrl_cfg)
            self.assertEqual(ctrl_run.status, "completed")
            self.assertTrue(any(r.pipeline_type == "hierarchical" and r.model_calls > 1 for r in ctrl_results))

            # 4. Run End-to-End BM25 RAG experiment
            rag_cfg = ExperimentConfig(
                experiment_name="integration_rag",
                dataset_id="synthetic_v1",
                evaluation_mode="end_to_end_rag",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5],
                position_bins=[0],
                strategies=["baseline_order", "balanced_edge"],
                max_cases=3,
                retrieval_top_k=5,
                random_seed=42,
            )
            rag_run, rag_results = runner.run(rag_cfg)
            self.assertEqual(rag_run.status, "completed")
            self.assertTrue(all(r.retrieval_recall_at_k is not None for r in rag_results))
            breakdown = summarize_failure_breakdown(rag_results)
            self.assertGreater(sum(breakdown.values()), 0)

            # 5. Export to CSV and JSON and validate contents
            csv_str = results_to_csv_string(ctrl_results)
            csv_rows = list(csv.DictReader(io.StringIO(csv_str)))
            self.assertEqual(len(csv_rows), len(ctrl_results))

            json_str = results_to_json_string(ctrl_run, ctrl_results)
            bundle = json.loads(json_str)
            self.assertTrue(bundle["is_mock_output"])
            self.assertEqual(len(bundle["results"]), len(ctrl_results))
            self.assertIn("overall_position_summary", bundle)
            self.assertIn("grouped_summaries", bundle)


if __name__ == "__main__":
    unittest.main()
