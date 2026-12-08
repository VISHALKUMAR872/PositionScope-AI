"""Tests for v18 closed-book/gold-only ceilings, ceiling-normalized metrics, and hardware/timing telemetry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from positionscope.context import build_context_for_strategy
from positionscope.evaluation import compute_ceiling_normalized_metrics
from positionscope.experiments import ExperimentRunner, plan_experiment, positions_for_strategy
from positionscope.experiments.prompts import (
    build_closed_book_messages,
    compute_closed_book_prompt_hash,
)
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider, OllamaProvider, collect_hardware_telemetry
from positionscope.schemas import (
    BenchmarkCase,
    ChunkRecord,
    DatasetRecord,
    DocumentRecord,
    ExperimentConfig,
    TestCaseResult,
)


def _make_result(
    case_id: str,
    *,
    strategy: str,
    ctx_len: int,
    em: float,
    f1: float,
    pos: int | None = None,
) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{case_id}_{strategy}_{ctx_len}_{pos}",
        run_id="run_test",
        case_id=case_id,
        provider="mock",
        model="mock-v1",
        evaluation_mode="controlled_oracle",
        strategy=strategy,
        pipeline_type="single_pass",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 100,
        requested_position=pos,
        actual_position=(pos / 100.0) if pos is not None else None,
        question="Q?",
        predicted_answer="ans",
        gold_answer="ans",
        answer_exact_match=em,
        answer_f1=f1,
        status="completed",
    )


class TestV18CeilingsAndTelemetry(unittest.TestCase):
    def test_closed_book_and_gold_only_strategies_and_planner(self) -> None:
        ev = [
            ChunkRecord(
                chunk_id="ev1",
                source_document_id="d1",
                source_filename="a.txt",
                chunk_index=0,
                text="Alpha evidence text.",
                character_count=20,
                token_count=4,
            ),
            ChunkRecord(
                chunk_id="ev2",
                source_document_id="d1",
                source_filename="b.txt",
                chunk_index=1,
                text="Beta evidence text.",
                character_count=19,
                token_count=4,
            ),
        ]
        dist = [
            ChunkRecord(
                chunk_id=f"dist{i}",
                source_document_id="d2",
                source_filename="d.txt",
                chunk_index=i,
                text=f"Distractor {i} text.",
                character_count=18,
                token_count=4,
            )
            for i in range(8)
        ]

        cb = build_context_for_strategy(
            strategy="closed_book",
            evaluation_mode="controlled_oracle",
            evidence_chunks=ev,
            distractor_chunks=dist,
        )
        self.assertEqual(cb.strategy_name, "closed_book")
        self.assertEqual(cb.rendered.ordered_chunks, [])
        self.assertEqual(cb.rendered.context_text, "")
        self.assertEqual(cb.rendered.total_context_tokens, 0)
        self.assertIsNone(cb.rendered.requested_position)

        go = build_context_for_strategy(
            strategy="gold_only",
            evaluation_mode="controlled_oracle",
            evidence_chunks=ev,
            distractor_chunks=dist,
        )
        self.assertEqual(go.strategy_name, "gold_only")
        self.assertEqual([c.chunk_id for c in go.rendered.ordered_chunks], ["ev1", "ev2"])
        self.assertEqual(go.rendered.requested_position, 0)
        self.assertGreater(go.rendered.total_context_tokens, 0)

        cfg = ExperimentConfig(
            dataset_id="ds_test",
            strategies=["closed_book", "gold_only"],
            context_lengths=[5, 10],
            max_cases=2,
        )
        self.assertEqual(positions_for_strategy(cfg, "closed_book"), [None])
        self.assertEqual(positions_for_strategy(cfg, "gold_only"), [0])

        cases = [
            BenchmarkCase(
                case_id=f"c{i}",
                dataset_id="ds_test",
                question="What is alpha?",
                gold_answer="alpha",
                evidence_ids=["ev1", "ev2"],
                distractor_ids=[c.chunk_id for c in dist],
            )
            for i in range(2)
        ]
        plan = plan_experiment(cfg, cases, ev + dist)
        self.assertTrue(plan.is_valid)
        # 2 cases x (1 closed_book + 1 gold_only) = 4 (not duplicated across 5 & 10)
        self.assertEqual(plan.total_conditions, 4)
        self.assertEqual(plan.estimated_model_calls, 4)

    def test_closed_book_prompt_and_runner_end_to_end(self) -> None:
        msgs = build_closed_book_messages("Who wrote Hamlet?")
        self.assertEqual(len(msgs), 2)
        self.assertIn("Who wrote Hamlet?", msgs[1]["content"])
        self.assertNotIn("Document context:", msgs[1]["content"])
        self.assertEqual(len(compute_closed_book_prompt_hash()), 16)

        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Repository(Database(Path(tmpdir) / "test.db"))
            chunks = [
                ChunkRecord(
                    chunk_id="ev1",
                    source_document_id="doc1",
                    source_filename="s.txt",
                    chunk_index=0,
                    text="The policy retention period is 14 days.",
                    character_count=39,
                    token_count=8,
                ),
                ChunkRecord(
                    chunk_id="ev2",
                    source_document_id="doc1",
                    source_filename="s.txt",
                    chunk_index=1,
                    text="Audits happen every 14 days.",
                    character_count=28,
                    token_count=6,
                ),
            ] + [
                ChunkRecord(
                    chunk_id=f"d{i}",
                    source_document_id="doc1",
                    source_filename="d.txt",
                    chunk_index=i,
                    text=f"Unrelated distractor sentence number {i}.",
                    character_count=40,
                    token_count=7,
                )
                for i in range(8)
            ]
            cases = [
                BenchmarkCase(
                    case_id="case_01",
                    dataset_id="ds1",
                    question="What is the retention period?",
                    gold_answer="14 days",
                    evidence_ids=["ev1", "ev2"],
                    distractor_ids=[f"d{i}" for i in range(8)],
                )
            ]
            repo.save_document(
                DocumentRecord(
                    document_id="doc1",
                    filename="s.txt",
                    file_type="txt",
                    file_size_bytes=200,
                    sha256="abc123",
                    character_count=200,
                    chunk_count=len(chunks),
                ),
                chunks,
            )
            repo.save_dataset(
                DatasetRecord(
                    dataset_id="ds1",
                    name="Test DS",
                    source_type="synthetic",
                    case_count=1,
                    chunk_count=len(chunks),
                ),
                cases,
                [c.chunk_id for c in chunks],
            )

            cfg = ExperimentConfig(
                dataset_id="ds1",
                provider="mock",
                model="mock-v1",
                strategies=["closed_book", "gold_only"],
                context_lengths=[5, 10],
                max_cases=1,
            )
            runner = ExperimentRunner(repo, MockLLMProvider())
            run_rec, results = runner.run(cfg)
            self.assertEqual(run_rec.status, "completed")
            self.assertEqual(len(results), 2)
            self.assertIn("hardware", run_rec.model_metadata)
            self.assertIn("python_version", run_rec.model_metadata["hardware"])

            by_strat = {r.strategy: r for r in results}
            self.assertEqual(by_strat["closed_book"].context_length_chunks, 0)
            self.assertEqual(by_strat["closed_book"].context_tokens, 0)
            self.assertEqual(by_strat["gold_only"].context_length_chunks, 2)
            self.assertGreater(by_strat["gold_only"].context_tokens, 0)

    def test_compute_ceiling_normalized_metrics(self) -> None:
        cb, go, tgt = [], [], []
        for i in range(10):
            cid = f"c{i:02d}"
            # Closed book = 0.2, Gold only = 0.8 -> headroom = 0.6
            # Target = 0.5 -> normalized = (0.5 - 0.2) / (0.8 - 0.2) = 0.5
            cb_em = 1.0 if i < 2 else 0.0
            go_em = 1.0 if i < 8 else 0.0
            t_em = 1.0 if i < 5 else 0.0
            cb.append(_make_result(cid, strategy="closed_book", ctx_len=0, em=cb_em, f1=cb_em))
            go.append(_make_result(cid, strategy="gold_only", ctx_len=2, em=go_em, f1=go_em, pos=0))
            for pos in (0, 50):
                tgt.append(_make_result(cid, strategy="baseline_order", ctx_len=40, em=t_em, f1=t_em, pos=pos))

        out = compute_ceiling_normalized_metrics(
            tgt,
            cb,
            go,
            target_context_length=40,
            target_strategy="baseline_order",
            n_bootstrap=1000,
            seed=42,
        )
        self.assertEqual(out["n_cases"], 10)
        self.assertAlmostEqual(out["em"]["closed_book_mean"], 0.2, places=6)
        self.assertAlmostEqual(out["em"]["gold_only_mean"], 0.8, places=6)
        self.assertAlmostEqual(out["em"]["target_mean"], 0.5, places=6)
        self.assertAlmostEqual(out["em"]["oracle_headroom"], 0.6, places=6)
        self.assertAlmostEqual(out["em"]["ceiling_normalized"], 0.5, places=6)
        self.assertIsNotNone(out["em"]["ceiling_normalized_ci95"])
        lo, hi = out["em"]["ceiling_normalized_ci95"]
        self.assertLessEqual(lo, 0.5)
        self.assertGreaterEqual(hi, 0.5)

    def test_hardware_telemetry_parses_nvidia_smi(self) -> None:
        fake_proc = MagicMock(returncode=0, stdout="NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 560.94\n")
        with patch("positionscope.providers.base.subprocess.run", return_value=fake_proc):
            hw = collect_hardware_telemetry()
        self.assertTrue(hw["gpu_available"])
        self.assertEqual(len(hw["gpus"]), 1)
        self.assertEqual(hw["gpus"][0]["name"], "NVIDIA GeForce RTX 4060 Laptop GPU")
        self.assertEqual(hw["gpus"][0]["vram_mb"], 8188)
        self.assertEqual(hw["gpus"][0]["driver_version"], "560.94")

    def test_ollama_prefill_and_decode_tok_per_sec(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "model": "qwen3.5:4b",
            "done": True,
            "done_reason": "stop",
            "message": {"content": '{"answer": "14 days", "evidence_ids": ["ev1"], "abstained": false}'},
            "prompt_eval_count": 1000,
            "prompt_eval_duration": 500_000_000,  # 0.5s -> 2000.0 tok/s
            "eval_count": 50,
            "eval_duration": 1_000_000_000,  # 1.0s -> 50.0 tok/s
            "total_duration": 1_600_000_000,
        }
        provider = OllamaProvider(fixed_num_ctx=16384)
        with patch("positionscope.providers.ollama.requests.post", return_value=mock_resp):
            res = provider.generate([{"role": "user", "content": "hi"}], model="qwen3.5:4b")
        self.assertEqual(res.raw_metadata["prompt_eval_duration_ns"], 500_000_000)
        self.assertEqual(res.raw_metadata["eval_duration_ns"], 1_000_000_000)
        self.assertAlmostEqual(res.raw_metadata["prefill_tok_per_sec"], 2000.0, places=2)
        self.assertAlmostEqual(res.raw_metadata["decode_tok_per_sec"], 50.0, places=2)


if __name__ == "__main__":
    unittest.main()
