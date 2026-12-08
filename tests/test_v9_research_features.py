"""Unit and integration tests for v9 research features:
1. Model digest/version tracking + dynamic Ollama num_ctx scaling for 40-chunk contexts
2. Per-evidence positional telemetry (evidence_positions, evidence_span)
3. Parse-recovery metrics separating answer validity from response validity
4. Error analysis by question category
5. Position x context-length interaction analysis (5, 10, 20, 40 chunks)
6. Backward-compatible SQLite schema migration on pre-v9 databases
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.context import render_and_measure_context
from positionscope.datasets import generate_multi_evidence_benchmark
from positionscope.evaluation import (
    classify_question_category,
    compute_error_analysis_by_category,
    compute_operational_metrics,
    compute_position_x_length_interaction,
)
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider, OllamaProvider
from positionscope.reporting import (
    build_export_bundle,
    generate_pdf_report_bytes,
    results_to_csv_string,
)
from positionscope.schemas import ChunkRecord, ExperimentConfig, ExperimentRunRecord, TestCaseResult


class TestV9ResearchFeatures(unittest.TestCase):
    def test_ollama_model_digest_and_dynamic_num_ctx_for_40_chunks(self) -> None:
        prov = OllamaProvider(base_url="http://localhost:11434")

        mock_tags = MagicMock()
        mock_tags.status_code = 200
        mock_tags.json.return_value = {
            "models": [
                {
                    "name": "llama3.2:3b",
                    "digest": "sha256:abcdef1234567890",
                    "size": 2019393189,
                    "details": {
                        "family": "llama",
                        "parameter_size": "3.2B",
                        "quantization_level": "Q4_K_M",
                        "format": "gguf",
                    },
                }
            ]
        }
        with patch("positionscope.providers.ollama.requests.get", return_value=mock_tags):
            info = prov.get_model_info("llama3.2:3b")
        self.assertEqual(info["model_digest"], "sha256:abcdef1234567890")
        self.assertEqual(info["parameter_size"], "3.2B")
        self.assertEqual(info["quantization_level"], "Q4_K_M")

        # Verify 40-chunk large prompt (~27,000 chars ~ 9,000 tokens) scales num_ctx to 16384
        captured = {}

        def _fake_post(url, json=None, timeout=None):
            captured["payload"] = json
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "model": "llama3.2:3b",
                "message": {"content": '{"answer": "ok", "evidence_ids": [], "abstained": false}'},
                "prompt_eval_count": 9000,
                "eval_count": 20,
                "done": True,
            }
            return resp

        with patch("positionscope.providers.ollama.requests.post", side_effect=_fake_post):
            res = prov.generate(
                [{"role": "user", "content": "word " * 6000}],
                model="llama3.2:3b",
                max_tokens=256,
            )
        self.assertEqual(captured["payload"]["options"]["num_ctx"], 16384)
        self.assertEqual(res.raw_metadata["num_ctx_requested"], 16384)

    def test_per_evidence_positional_telemetry_and_span(self) -> None:
        chunks = [
            ChunkRecord(
                chunk_id=f"c_{i}",
                source_document_id="doc1",
                source_filename="doc.txt",
                chunk_index=i,
                text="Passage text " * 20,
                character_count=260,
            )
            for i in range(6)
        ]
        # Dual-edge placement: evidence at index 0 and index 5
        rendered = render_and_measure_context(chunks, ["c_0", "c_5"], requested_position=0)
        self.assertEqual(len(rendered.evidence_positions), 2)
        self.assertLess(rendered.evidence_positions[0], 0.2)
        self.assertGreater(rendered.evidence_positions[1], 0.8)
        self.assertIsNotNone(rendered.evidence_span)
        assert rendered.evidence_span is not None
        self.assertGreater(rendered.evidence_span, 0.7)
        # Midpoint average is ~0.5, while span reveals the true dual-edge spread!
        self.assertAlmostEqual(rendered.actual_position or 0.0, 0.5, delta=0.1)

    def test_parse_recovery_metrics_separate_response_from_answer_validity(self) -> None:
        rows = [
            TestCaseResult(
                result_id="r1", run_id="run1", case_id="c1", provider="ollama", model="m",
                evaluation_mode="controlled_oracle", strategy="baseline_order",
                context_length_chunks=20, context_tokens=2000, question="q?",
                answer_exact_match=1.0, answer_f1=1.0, parse_status="ok", status="completed",
            ),
            TestCaseResult(
                result_id="r2", run_id="run1", case_id="c2", provider="ollama", model="m",
                evaluation_mode="controlled_oracle", strategy="baseline_order",
                context_length_chunks=20, context_tokens=2000, question="q?",
                answer_exact_match=0.0, answer_f1=0.0, parse_status="fenced_ok", status="completed",
            ),
            TestCaseResult(
                result_id="r3", run_id="run1", case_id="c3", provider="ollama", model="m",
                evaluation_mode="controlled_oracle", strategy="baseline_order",
                context_length_chunks=20, context_tokens=2000, question="q?",
                answer_exact_match=1.0, answer_f1=1.0, parse_status="truncated_recovered", status="completed",
            ),
            TestCaseResult(
                result_id="r4", run_id="run1", case_id="c4", provider="ollama", model="m",
                evaluation_mode="controlled_oracle", strategy="baseline_order",
                context_length_chunks=20, context_tokens=2000, question="q?",
                answer_exact_match=0.0, answer_f1=0.0, parse_status="parse_error", status="completed",
            ),
        ]
        ops = compute_operational_metrics(rows)
        self.assertEqual(ops["parse_ok_count"], 1)
        self.assertEqual(ops["fenced_ok_count"], 1)
        self.assertEqual(ops["truncated_recovered_count"], 1)
        self.assertEqual(ops["parse_error_count"], 1)
        self.assertAlmostEqual(ops["strict_json_rate"], 0.5)
        self.assertAlmostEqual(ops["answer_usable_rate"], 0.75)
        self.assertAlmostEqual(ops["truncated_recovered_rate"], 0.25)
        self.assertAlmostEqual(ops["strict_only_mean_em"], 0.5)
        self.assertAlmostEqual(ops["mean_em"], 0.5)

    def test_question_category_classification_and_error_analysis(self) -> None:
        self.assertEqual(classify_question_category("Are both films from France?", "yes"), "yes_no")
        self.assertEqual(classify_question_category("Which river is longer, A or B?", "River A", {"question_type": "comparison"}), "comparison")
        self.assertEqual(classify_question_category("In what year was the book released?", "2002"), "temporal_numeric")
        self.assertEqual(classify_question_category("Who directed the second film?", "Oliver Parker"), "person_entity")
        self.assertEqual(classify_question_category("Where is the headquarters located?", "London"), "location_entity")

        rows = [
            TestCaseResult(
                result_id="r1", run_id="run1", case_id="c1", provider="ollama", model="m",
                evaluation_mode="controlled_oracle", strategy="baseline_order",
                context_length_chunks=20, context_tokens=2000,
                question="Are both bands from the same country?", gold_answer="yes",
                question_category="yes_no", answer_exact_match=1.0, answer_f1=1.0,
            ),
            TestCaseResult(
                result_id="r2", run_id="run1", case_id="c2", provider="ollama", model="m",
                evaluation_mode="controlled_oracle", strategy="baseline_order",
                context_length_chunks=20, context_tokens=2000,
                question="Who directed the film?", gold_answer="Jane Doe",
                question_category="person_entity", answer_exact_match=0.0, answer_f1=0.2,
                parse_status="parse_error",
            ),
        ]
        cats = compute_error_analysis_by_category(rows)
        cat_map = {c["question_category"]: c for c in cats}
        self.assertEqual(cat_map["yes_no"]["mean_em"], 1.0)
        self.assertEqual(cat_map["person_entity"]["mean_em"], 0.0)
        self.assertEqual(cat_map["person_entity"]["parse_error_rate"], 1.0)

    def test_position_x_context_length_interaction_across_5_10_20_40(self) -> None:
        # Synthetic scaling: as context grows from 5 -> 10 -> 20 -> 40,
        # 0% stays 0.80, 50% drops linearly (0.80 -> 0.70 -> 0.50 -> 0.20), 100% drops (0.80 -> 0.70 -> 0.50 -> 0.30)
        configs = [
            (5, {0: 0.8, 50: 0.8, 100: 0.8}),
            (10, {0: 0.8, 50: 0.7, 100: 0.7}),
            (20, {0: 0.8, 50: 0.5, 100: 0.5}),
            (40, {0: 0.8, 50: 0.2, 100: 0.3}),
        ]
        rows = []
        idx = 0
        for ctx_len, bin_ems in configs:
            for pos_bin, target_em in bin_ems.items():
                n_correct = int(round(target_em * 10))
                for i in range(10):
                    rows.append(
                        TestCaseResult(
                            result_id=f"r_{idx}", run_id="run_scale", case_id=f"c_{i}",
                            provider="ollama", model="m", evaluation_mode="controlled_oracle",
                            strategy="baseline_order", context_length_chunks=ctx_len,
                            context_tokens=ctx_len * 150, requested_position=pos_bin,
                            actual_position=pos_bin / 100.0, question="Who?",
                            answer_exact_match=1.0 if i < n_correct else 0.0,
                            answer_f1=1.0 if i < n_correct else 0.0,
                        )
                    )
                    idx += 1

        inter = compute_position_x_length_interaction(rows, strategy="baseline_order")
        self.assertEqual(inter["context_lengths"], [5, 10, 20, 40])
        self.assertGreater(inter["gap_slope_per_10_chunks"], 0.0)
        self.assertGreater(inter["end_decay_slope_per_10_chunks"], 0.0)
        self.assertLess(inter["mean_em_slope_per_10_chunks"], 0.0)

        # Verify PDF and JSON export include the new sections cleanly
        run = ExperimentRunRecord(
            run_id="run_scale", experiment_name="scale_study", dataset_id="hotpotqa_test",
            evaluation_mode="controlled_oracle", provider="ollama", model="llama3.2:3b",
            model_digest="sha256:1234567890abcdef", status="completed",
        )
        bundle = build_export_bundle(run, rows)
        self.assertEqual(bundle["schema_version"], "1.1")
        self.assertEqual(bundle["position_x_length_interaction"]["context_lengths"], [5, 10, 20, 40])
        self.assertTrue(len(bundle["error_analysis_by_category"]) >= 1)

        csv_out = results_to_csv_string(rows[:2])
        self.assertIn("evidence_positions", csv_out)
        self.assertIn("evidence_span", csv_out)
        self.assertIn("question_category", csv_out)

        pdf_bytes = generate_pdf_report_bytes(run, rows)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

    def test_backward_compatible_sqlite_migration_and_e2e_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            # Create a pre-v9 database without the new columns
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE experiment_runs (
                    run_id TEXT PRIMARY KEY, experiment_name TEXT NOT NULL, dataset_id TEXT NOT NULL,
                    evaluation_mode TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', total_planned INTEGER NOT NULL DEFAULT 0,
                    completed_count INTEGER NOT NULL DEFAULT 0, error_count INTEGER NOT NULL DEFAULT 0,
                    prompt_version TEXT NOT NULL DEFAULT 'v1.0', prompt_hash TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL, completed_at TEXT
                );
                CREATE TABLE test_case_results (
                    result_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, case_id TEXT NOT NULL,
                    provider TEXT NOT NULL, model TEXT NOT NULL, model_version TEXT,
                    evaluation_mode TEXT NOT NULL, strategy TEXT NOT NULL, pipeline_type TEXT NOT NULL DEFAULT 'single_pass',
                    context_length_chunks INTEGER NOT NULL, context_tokens INTEGER NOT NULL,
                    requested_position INTEGER, actual_position REAL, question TEXT NOT NULL,
                    predicted_answer TEXT NOT NULL DEFAULT '', gold_answer TEXT NOT NULL DEFAULT '',
                    answer_exact_match REAL NOT NULL DEFAULT 0.0, answer_f1 REAL NOT NULL DEFAULT 0.0,
                    predicted_evidence_ids_json TEXT NOT NULL DEFAULT '[]', gold_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                    evidence_precision REAL, evidence_recall REAL, retrieval_recall_at_k REAL,
                    retrieved_chunk_ids_json TEXT NOT NULL DEFAULT '[]', context_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                    abstained INTEGER NOT NULL DEFAULT 0, parse_status TEXT NOT NULL DEFAULT 'ok',
                    raw_response TEXT, rendered_context TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
                    total_tokens INTEGER, model_calls INTEGER NOT NULL DEFAULT 1, latency_ms REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'completed', error_type TEXT, error_message TEXT,
                    seed INTEGER NOT NULL DEFAULT 42, metadata_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()

            # Initializing Database must safely migrate and allow full ExperimentRunner execution
            repo = Repository(Database(db_path))
            doc, chunks, ds, cases = generate_multi_evidence_benchmark(seed=42)
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])

            cfg = ExperimentConfig(
                experiment_name="v9_migrated_e2e",
                dataset_id=ds.dataset_id,
                evaluation_mode="controlled_oracle",
                provider="mock",
                model="mock-position-v1",
                context_lengths=[5, 10],
                position_bins=[0, 50, 100],
                strategies=["baseline_order", "balanced_edge"],
                max_cases=2,
            )
            run_rec, results = ExperimentRunner(repo, MockLLMProvider()).run(cfg)
            self.assertEqual(run_rec.status, "completed")
            # Reload from SQLite and verify per-evidence telemetry + question_category persisted
            loaded = repo.get_results_for_run(run_rec.run_id)
            self.assertEqual(len(loaded), len(results))
            self.assertTrue(all(len(r.evidence_positions) == 2 for r in loaded))
            self.assertTrue(all(r.evidence_span is not None for r in loaded))
            self.assertTrue(all(r.question_category is not None for r in loaded))


if __name__ == "__main__":
    unittest.main()
