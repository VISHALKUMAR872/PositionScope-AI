"""Unit tests for v13 rigor upgrades:
1. Fixed num_ctx override in OllamaProvider & ExperimentConfig (removes dynamic num_ctx confounding)
2. Prompt-token distribution statistics per condition
3. Exact passage-identity & evidence-position alignment verification across ablation conditions
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.evaluation import summarize_token_distribution, verify_ablation_alignment
from positionscope.providers import OllamaProvider
from positionscope.schemas import ExperimentConfig, TestCaseResult


class TestV13RigorUpgrades(unittest.TestCase):
    def test_ollama_fixed_num_ctx_overrides_dynamic_scaling(self) -> None:
        prov = OllamaProvider(base_url="http://localhost:11434", fixed_num_ctx=16384)
        captured = {}

        def _fake_post(url, json=None, timeout=None):
            captured["payload"] = json
            m = MagicMock()
            m.status_code = 200
            m.json.return_value = {
                "model": "qwen3.5:4b",
                "message": {"content": '{"answer": "ok", "evidence_ids": [], "abstained": false}'},
                "prompt_eval_count": 500,
                "eval_count": 15,
                "done": True,
            }
            return m

        with patch("positionscope.providers.ollama.requests.post", side_effect=_fake_post):
            res = prov.generate([{"role": "user", "content": "Short 5-chunk prompt"}], model="qwen3.5:4b")

        self.assertEqual(captured["payload"]["options"]["num_ctx"], 16384)
        self.assertEqual(res.raw_metadata["num_ctx_requested"], 16384)
        self.assertEqual(res.raw_metadata["num_ctx_mode"], "fixed")

        cfg = ExperimentConfig(dataset_id="hotpotqa_test", num_ctx=16384)
        self.assertEqual(cfg.num_ctx, 16384)

    def test_summarize_token_distribution_percentiles(self) -> None:
        stats = summarize_token_distribution([1000, 2000, 3000, 4000, 5000, None])
        self.assertEqual(stats["n"], 5)
        self.assertEqual(stats["min"], 1000)
        self.assertEqual(stats["p25"], 2000.0)
        self.assertEqual(stats["median"], 3000.0)
        self.assertEqual(stats["mean"], 3000.0)
        self.assertEqual(stats["p75"], 4000.0)
        self.assertEqual(stats["max"], 5000)

    def test_verify_ablation_alignment_checks_passage_identity_and_positions(self) -> None:
        short_row = TestCaseResult(
            result_id="r_s", run_id="run_b", case_id="c1", provider="ollama", model="m",
            evaluation_mode="controlled_oracle", strategy="baseline_order",
            context_length_chunks=10, context_tokens=1500, prompt_tokens=1700,
            requested_position=50, actual_position=0.50, evidence_span=0.10,
            gold_evidence_ids=["e1", "e2"],
            context_chunk_ids=["d1", "d2", "d3", "d4", "e1", "e2", "d5", "d6", "d7", "d8"],
            question="q?",
        )
        hard_row = TestCaseResult(
            result_id="r_h", run_id="run_b", case_id="c1", provider="ollama", model="m",
            evaluation_mode="controlled_oracle", strategy="baseline_order",
            context_length_chunks=40, context_tokens=6000, prompt_tokens=6200,
            requested_position=50, actual_position=0.505, evidence_span=0.03,
            gold_evidence_ids=["e1", "e2"],
            context_chunk_ids=["e1", "e2"] + [f"d{i}" for i in range(1, 39)],
            question="q?",
        )
        neut_row = TestCaseResult(
            result_id="r_n", run_id="run_n", case_id="c1", provider="ollama", model="m",
            evaluation_mode="controlled_oracle", strategy="baseline_order",
            context_length_chunks=40, context_tokens=4800, prompt_tokens=5000,
            requested_position=50, actual_position=0.500, evidence_span=0.035,
            gold_evidence_ids=["e1", "e2"],
            context_chunk_ids=["e1", "e2"] + [f"d{i}" for i in range(1, 9)] + [f"filler_c1_{i:03d}" for i in range(30)],
            question="q?",
        )
        align = verify_ablation_alignment([short_row, hard_row], [neut_row], short_length=10, long_length=40)
        self.assertEqual(align["gold_evidence_identity_match_rate"], 1.0)
        self.assertEqual(align["hard_distractor_identity_match_rate"], 1.0)
        self.assertAlmostEqual(align["mean_abs_actual_position_diff_long"], 0.005, places=5)
        self.assertEqual(align["prompt_tokens_distribution"]["10_chunks"]["median"], 1700.0)
        self.assertEqual(align["prompt_tokens_distribution"]["40_chunks_neutral_filler"]["median"], 5000.0)
        self.assertEqual(align["prompt_tokens_distribution"]["40_chunks_hard_negative"]["median"], 6200.0)


if __name__ == "__main__":
    unittest.main()
