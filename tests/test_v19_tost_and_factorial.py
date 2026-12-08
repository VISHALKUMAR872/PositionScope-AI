"""Tests for v19 TOST equivalence, direct paired cross-model ceiling inference, factorial padding, and /api/ps VRAM allocation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from positionscope.evaluation import (
    paired_cross_model_ceiling_comparison,
    summarize_throughput_distribution,
    tost_paired_equivalence,
)
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import MockLLMProvider, OllamaProvider
from positionscope.schemas import (
    BenchmarkCase,
    ChunkRecord,
    TestCaseResult,
)


def _mk(
    cid: str,
    *,
    em: float,
    f1: float,
    strat: str = "baseline_order",
    ctx_len: int = 40,
    pf: float | None = 3000.0,
    dc: float | None = 55.0,
) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{cid}_{strat}_{ctx_len}",
        run_id="run_x",
        case_id=cid,
        provider="ollama",
        model="m",
        evaluation_mode="controlled_oracle",
        strategy=strat,
        pipeline_type="single_pass",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 150,
        requested_position=50,
        actual_position=0.5,
        question="Q?",
        predicted_answer="a",
        gold_answer="a",
        answer_exact_match=em,
        answer_f1=f1,
        latency_ms=4200.0,
        status="completed",
        metadata={"provider_meta": {"prefill_tok_per_sec": pf, "decode_tok_per_sec": dc}},
    )


class TestV19TostAndFactorial(unittest.TestCase):
    def test_tost_paired_equivalence_distinguishes_equivalent_and_different(self) -> None:
        # Tight differences around 0 -> equivalent within +/-0.05
        eq_diffs = [0.005, -0.004, 0.002, -0.003, 0.001, 0.0, -0.002, 0.004, -0.001, 0.003] * 2
        res_eq = tost_paired_equivalence(eq_diffs, margin=0.05, alpha=0.05, n_bootstrap=2000, n_permutations=2000, seed=42)
        self.assertTrue(res_eq["equivalent"])
        self.assertEqual(res_eq["conclusion"], "equivalent")
        self.assertLess(res_eq["p_tost_boot"], 0.05)
        self.assertLess(res_eq["p_tost_perm"], 0.05)
        self.assertGreater(res_eq["p_two_sided_diff"], 0.1)

        # Large positive shift (+0.10) -> fails TOST and significantly different
        diff_vals = [0.09, 0.11, 0.10, 0.08, 0.12, 0.10, 0.09, 0.11, 0.10, 0.10] * 2
        res_diff = tost_paired_equivalence(diff_vals, margin=0.05, alpha=0.05, n_bootstrap=2000, n_permutations=2000, seed=42)
        self.assertFalse(res_diff["equivalent"])
        self.assertEqual(res_diff["conclusion"], "significantly_different")
        self.assertGreater(res_diff["p_tost_boot"], 0.5)
        self.assertLess(res_diff["p_two_sided_diff"], 0.01)

    def test_paired_cross_model_ceiling_comparison(self) -> None:
        cb_a, go_a, h_a, l_a = [], [], [], []
        cb_b, go_b, h_b, l_b = [], [], [], []
        for i in range(20):
            cid = f"c{i:02d}"
            # Model A: CB=0.2, GO=0.8 -> headroom=0.6; 40-hard=0.75 (norm=0.917), 40-lowr=0.80 (norm=1.0)
            cb_a.append(_mk(cid, em=1.0 if i < 4 else 0.0, f1=1.0 if i < 4 else 0.0, strat="closed_book", ctx_len=0))
            go_a.append(_mk(cid, em=1.0 if i < 16 else 0.0, f1=1.0 if i < 16 else 0.0, strat="gold_only", ctx_len=2))
            h_a.append(_mk(cid, em=1.0 if i < 15 else 0.0, f1=1.0 if i < 15 else 0.0))
            l_a.append(_mk(cid, em=1.0 if i < 16 else 0.0, f1=1.0 if i < 16 else 0.0))

            # Model B: CB=0.1, GO=0.7 -> headroom=0.6; 40-hard=0.25 (norm=0.25), 40-lowr=0.35 (norm=0.417)
            cb_b.append(_mk(cid, em=1.0 if i < 2 else 0.0, f1=1.0 if i < 2 else 0.0, strat="closed_book", ctx_len=0))
            go_b.append(_mk(cid, em=1.0 if i < 14 else 0.0, f1=1.0 if i < 14 else 0.0, strat="gold_only", ctx_len=2))
            h_b.append(_mk(cid, em=1.0 if i < 5 else 0.0, f1=1.0 if i < 5 else 0.0))
            l_b.append(_mk(cid, em=1.0 if i < 7 else 0.0, f1=1.0 if i < 7 else 0.0))

        out = paired_cross_model_ceiling_comparison(
            conditions_a={"40_hard": h_a, "40_lowr": l_a},
            closed_book_a=cb_a,
            gold_only_a=go_a,
            conditions_b={"40_hard": h_b, "40_lowr": l_b},
            closed_book_b=cb_b,
            gold_only_b=go_b,
            n_bootstrap=1000,
            n_permutations=1000,
            seed=42,
        )
        hard_em = out["conditions"]["40_hard"]["em"]
        self.assertLess(hard_em["norm_diff_b_minus_a"], -0.5)
        self.assertLess(hard_em["norm_diff_p_holm_4"], 0.05)
        self.assertLess(hard_em["raw_diff_p_holm_4"], 0.05)

    def test_factorial_low_relevance_padding_retains_exact_hard_distractors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo = Repository(Database(Path(tmpdir) / "t.db"))
            runner = ExperimentRunner(repo, MockLLMProvider())
            chunks = {
                "ev1": ChunkRecord(chunk_id="ev1", source_document_id="d", source_filename="a.txt", chunk_index=0, text="gold evidence one", character_count=17, token_count=3),
            }
            hard_ids = []
            for i in range(12):
                cid = f"hard_{i:02d}"
                hard_ids.append(cid)
                txt = ("hard topic word " * (10 + i)).strip()
                chunks[cid] = ChunkRecord(chunk_id=cid, source_document_id="d", source_filename="h.txt", chunk_index=i, text=txt, character_count=len(txt), token_count=len(txt.split()))
            for i in range(30):
                cid = f"dist_{i:02d}"
                txt = ("unrelated archival record " * (8 + (i % 15))).strip()
                chunks[cid] = ChunkRecord(chunk_id=cid, source_document_id="d", source_filename="w.txt", chunk_index=i, text=txt, character_count=len(txt), token_count=len(txt.split()))

            case = BenchmarkCase(
                case_id="case_001",
                dataset_id="ds",
                question="What is the special target?",
                gold_answer="x",
                evidence_ids=["ev1"],
                distractor_ids=hard_ids,
            )
            chosen_matched = runner._deterministic_distractors(
                case=case,
                chunk_map=chunks,
                needed=12,
                seed=42,
                distractor_mode="low_relevance_padding",
                max_hard_distractors=4,
            )
            self.assertEqual(len(chosen_matched), 12)
            n_hard_retained = sum(1 for c in chosen_matched if c.chunk_id.startswith("hard_"))
            n_natural_pad = sum(1 for c in chosen_matched if c.chunk_id.startswith("dist_"))
            self.assertEqual(n_hard_retained, 4)
            self.assertEqual(n_natural_pad, 8)

    def test_ollama_runtime_allocation_and_throughput_distribution(self) -> None:
        mock_ps = MagicMock(status_code=200)
        mock_ps.json.return_value = {
            "models": [
                {
                    "name": "qwen3.5:4b",
                    "size": 4_000_000_000,
                    "size_vram": 4_000_000_000,
                    "context_length": 16384,
                }
            ]
        }
        provider = OllamaProvider()
        with patch("positionscope.providers.ollama.requests.get", return_value=mock_ps):
            alloc = provider.get_runtime_allocation("qwen3.5:4b")
        self.assertTrue(alloc["loaded"])
        self.assertEqual(alloc["vram_fraction"], 1.0)
        self.assertEqual(alloc["execution_mode"], "100%_gpu")
        self.assertEqual(alloc["context_length_loaded"], 16384)

        rows = [_mk(f"c{i}", em=1.0, f1=1.0, pf=2500.0 + i * 100.0, dc=50.0 + i) for i in range(10)]
        dist = summarize_throughput_distribution(rows)
        self.assertEqual(dist["prefill_tok_per_sec"]["n"], 10)
        self.assertIn("p10", dist["prefill_tok_per_sec"])
        self.assertIn("p95", dist["prefill_tok_per_sec"])
        self.assertEqual(dist["decode_tok_per_sec"]["n"], 10)


if __name__ == "__main__":
    unittest.main()
