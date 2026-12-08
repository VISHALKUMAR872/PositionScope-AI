"""Cross-model Difference-in-Differences (Model x Context-Length) interaction analyzer.

Computes for each pair of runs (Model A vs. Model B) over identical paired QA cases i:
    D_i = (EM_{B,40,i} - EM_{B,20,i}) - (EM_{A,40,i} - EM_{A,20,i})
with 95% case-level bootstrap CIs, paired sign-flip permutation p-values, and
Holm-Bonferroni multiple-comparison adjustment when comparing 3+ models.

Usage:
    $env:PYTHONPATH="src"
    python scripts/analyze_model_x_length.py --run-ids run_634a20d0f829 run_a99c2e875901
    python scripts/analyze_model_x_length.py --run-ids run_qwen run_llama run_gemma run_phi --length-a 20 --length-b 40
"""

from __future__ import annotations

import argparse
import itertools
import json

from positionscope.config import AppConfig
from positionscope.evaluation import (
    holm_bonferroni,
    model_x_length_interaction_comparison,
    paired_context_length_comparison,
)
from positionscope.persistence import Database, Repository


def main() -> None:
    parser = argparse.ArgumentParser(description="Model x Context-Length Difference-in-Differences analysis")
    parser.add_argument("--run-ids", nargs="+", required=True, help="Two or more run_ids from SQLite")
    parser.add_argument("--length-a", type=int, default=20, help="Shorter context length (default: 20)")
    parser.add_argument("--length-b", type=int, default=40, help="Longer context length (default: 40)")
    parser.add_argument("--strategy", default=None, help="Optional strategy filter (e.g., baseline_order)")
    args = parser.parse_args()

    if len(args.run_ids) < 2:
        raise SystemExit("Provide at least 2 --run-ids to compute Model x Context-Length interaction.")

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))

    loaded = []
    for rid in args.run_ids:
        run = repo.get_experiment_run(rid)
        if run is None:
            raise SystemExit(f"Run '{rid}' not found in {cfg.db_path}")
        res = repo.get_results_for_run(rid, include_blobs=False)
        label = f"{run.model} ({run.run_id})"
        loaded.append((run, label, res))

    print(f"=== Per-Model Paired Context-Length Degradation ({args.length_b} vs {args.length_a} chunks) ===\n")
    for _run, label, res in loaded:
        paired = paired_context_length_comparison(
            res,
            length_a=args.length_a,
            length_b=args.length_b,
            strategy=args.strategy,
        )
        print(
            f"  {label}: n={paired.get('n_cases')} | "
            f"EM {paired.get('mean_em_a')} -> {paired.get('mean_em_b')} | "
            f"Delta EM={paired.get('mean_delta_em'):+.4f} CI95={paired.get('delta_em_ci95')} (p={paired.get('em_p_value')}) | "
            f"Delta F1={paired.get('mean_delta_f1'):+.4f} CI95={paired.get('delta_f1_ci95')} (p={paired.get('f1_p_value')})"
        )

    print(f"\n=== Pairwise Model x Context-Length DiD Interaction: D_i = Delta_B,i - Delta_A,i ===\n")
    comparisons = []
    for (_ra, la, resa), (_rb, lb, resb) in itertools.combinations(loaded, 2):
        did = model_x_length_interaction_comparison(
            resa,
            resb,
            length_a=args.length_a,
            length_b=args.length_b,
            label_a=la,
            label_b=lb,
            strategy=args.strategy,
        )
        comparisons.append(did)

    if len(comparisons) > 1:
        adj_em = holm_bonferroni([c["did_em_p_value"] for c in comparisons if "did_em_p_value" in c])
        adj_f1 = holm_bonferroni([c["did_f1_p_value"] for c in comparisons if "did_f1_p_value" in c])
        for c, pe, pf in zip(comparisons, adj_em, adj_f1):
            c["did_em_p_holm"] = pe
            c["did_f1_p_holm"] = pf

    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
