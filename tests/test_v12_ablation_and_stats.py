"""Unit tests for v12: paired ablation decomposition (B=10,000, R=10,000) and Ollama version tracking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.evaluation import paired_ablation_decomposition
from positionscope.providers import OllamaProvider
from positionscope.schemas import TestCaseResult


def _row(idx: int, *, case_id: str, ctx_len: int, em: float, f1: float) -> TestCaseResult:
    return TestCaseResult(
        result_id=f"r_{idx}",
        run_id="run_test",
        case_id=case_id,
        provider="ollama",
        model="llama3.2:3b",
        evaluation_mode="controlled_oracle",
        strategy="baseline_order",
        context_length_chunks=ctx_len,
        context_tokens=ctx_len * 180,
        requested_position=0,
        actual_position=0.05,
        question="Sample?",
        answer_exact_match=em,
        answer_f1=f1,
    )


class TestV12AblationAndStats(unittest.TestCase):
    def test_paired_ablation_decomposition_exact_additivity_and_cis(self) -> None:
        # 20 cases:
        # short (10):      16/20 = 0.80 EM
        # long neutral:    10/20 = 0.50 EM -> length effect = -0.30 (significant)
        # long hard:        8/20 = 0.40 EM -> competition effect = -0.10
        # total effect:    -0.40 == (-0.30) + (-0.10)
        base_rows = []
        neut_rows = []
        idx = 0
        for i in range(20):
            cid = f"c_{i:02d}"
            base_rows.append(_row(idx, case_id=cid, ctx_len=10, em=1.0 if i < 16 else 0.0, f1=0.9 if i < 16 else 0.1))
            idx += 1
            base_rows.append(_row(idx, case_id=cid, ctx_len=40, em=1.0 if i < 8 else 0.0, f1=0.7 if i < 8 else 0.1))
            idx += 1
            neut_rows.append(_row(idx, case_id=cid, ctx_len=40, em=1.0 if i < 10 else 0.0, f1=0.75 if i < 10 else 0.1))
            idx += 1

        res = paired_ablation_decomposition(base_rows, neut_rows, short_length=10, long_length=40)
        self.assertEqual(res["n_cases"], 20)
        self.assertEqual(res["bootstrap_iterations"], 10000)
        self.assertEqual(res["permutation_iterations"], 10000)
        len_em = res["length_effect_neutral_minus_short"]["em"]
        comp_em = res["competition_effect_hard_minus_neutral"]["em"]
        tot_em = res["total_effect_hard_minus_short"]["em"]
        self.assertAlmostEqual(len_em["mean_delta"], -0.3)
        self.assertAlmostEqual(comp_em["mean_delta"], -0.1)
        self.assertAlmostEqual(tot_em["mean_delta"], -0.4)
        self.assertAlmostEqual(len_em["mean_delta"] + comp_em["mean_delta"], tot_em["mean_delta"])
        self.assertIsNotNone(len_em["ci95"])
        self.assertLess(len_em["p_value"], 0.05)

    def test_ollama_get_model_info_captures_server_version(self) -> None:
        prov = OllamaProvider(base_url="http://localhost:11434")

        def _fake_get(url, timeout=None):
            m = MagicMock()
            m.status_code = 200
            if url.endswith("/api/version"):
                m.json.return_value = {"version": "0.6.5"}
            else:
                m.json.return_value = {
                    "models": [
                        {
                            "name": "llama3.2:3b",
                            "digest": "sha256:abc",
                            "details": {"parameter_size": "3.2B", "quantization_level": "Q4_K_M"},
                        }
                    ]
                }
            return m

        with patch("positionscope.providers.ollama.requests.get", side_effect=_fake_get):
            info = prov.get_model_info("llama3.2:3b")
        self.assertEqual(info["ollama_version"], "0.6.5")
        self.assertEqual(info["response_format"], "json")
        self.assertIs(info["think"], False)


if __name__ == "__main__":
    unittest.main()
