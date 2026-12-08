"""Direct Model x Manipulation interaction test for the Context-Length vs. Topical-Competition ablation.

Tests whether Model B (e.g. Llama) and Model A (e.g. Qwen) respond differently to:
  1. Neutral-context expansion:  D_len_i  = (B_40_neut - B_10) - (A_40_neut - A_10)
  2. Topical competition:        D_comp_i = (B_40_hard - B_40_neut) - (A_40_hard - A_40_neut)
with B=10,000 percentile bootstrap CIs, R=10,000 two-sided sign-flip permutation p-values,
and Holm-Bonferroni correction across both the 8-test within-model family and the 4-test
cross-model interaction family.

Usage:
    $env:PYTHONPATH="src"
    python scripts/analyze_ablation_interaction.py \
      --base-a run_29090f521fd2 --neut-a run_6d9056b6cf0e --label-a qwen3.5:4b \
      --base-b run_b61052715f58 --neut-b run_7e55ca498ed4 --label-b llama3.2:3b
"""

from __future__ import annotations

import argparse
import json

from positionscope.config import AppConfig
from positionscope.evaluation import model_x_ablation_interaction_comparison
from positionscope.persistence import Database, Repository


def main() -> None:
    parser = argparse.ArgumentParser(description="Direct Model x Ablation interaction test")
    parser.add_argument("--base-a", required=True)
    parser.add_argument("--neut-a", required=True)
    parser.add_argument("--label-a", default="qwen3.5:4b")
    parser.add_argument("--base-b", required=True)
    parser.add_argument("--neut-b", required=True)
    parser.add_argument("--label-b", default="llama3.2:3b")
    parser.add_argument("--short-length", type=int, default=10)
    parser.add_argument("--long-length", type=int, default=40)
    parser.add_argument("--strategy", default=None)
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))

    res = model_x_ablation_interaction_comparison(
        repo.get_results_for_run(args.base_a, include_blobs=False),
        repo.get_results_for_run(args.neut_a, include_blobs=False),
        repo.get_results_for_run(args.base_b, include_blobs=False),
        repo.get_results_for_run(args.neut_b, include_blobs=False),
        short_length=args.short_length,
        long_length=args.long_length,
        label_a=args.label_a,
        label_b=args.label_b,
        strategy=args.strategy,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
