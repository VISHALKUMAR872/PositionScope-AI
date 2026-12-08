"""Audit a saved PositionScope AI scaling run from SQLite (P0 & P1 statistical diagnostics).

Usage:
    $env:PYTHONPATH="src"
    python scripts/analyze_scaling_run.py --run-id run_634a20d0f829
    python scripts/analyze_scaling_run.py --run-id run_634a20d0f829 --length-a 20 --length-b 40 --audit-category location_entity
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from positionscope.config import AppConfig
from positionscope.evaluation import (
    classify_question_category,
    compute_error_analysis_by_category,
    compute_position_x_length_interaction,
    paired_context_length_comparison,
)
from positionscope.persistence import Database, Repository


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical audit of a PositionScope AI scaling run")
    parser.add_argument("--run-id", required=True, help="Run ID stored in storage/positionscope.db")
    parser.add_argument("--strategy", default=None, help="Optional strategy filter (e.g., baseline_order)")
    parser.add_argument("--length-a", type=int, default=20, help="Baseline context length for paired test")
    parser.add_argument("--length-b", type=int, default=40, help="Longer context length for paired test")
    parser.add_argument("--audit-category", default="location_entity", help="Question category to audit in detail")
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))
    run = repo.get_experiment_run(args.run_id)
    if run is None:
        raise SystemExit(f"Run '{args.run_id}' not found in {cfg.db_path}")

    results = repo.get_results_for_run(args.run_id, include_blobs=False)
    print(f"=== Run Audit: {run.run_id} ({run.provider}/{run.model}) ===")
    if run.model_digest:
        print(f"Model Digest: {run.model_digest}")
    print(f"Total rows: {len(results)} | Strategy filter: {args.strategy or 'all'}\n")

    # 1. Position x Context-Length Interaction (excluding unbalanced 5-chunk bins from slopes)
    interaction = compute_position_x_length_interaction(results, strategy=args.strategy)
    print("1. Position x Context-Length Interaction (Case-Level 95% Bootstrap CIs + Balanced-Bin Slopes)")
    print(f"   Balanced lengths used for gap/decay slopes: {interaction['balanced_context_lengths']}")
    print(f"   Excluded unbalanced lengths: {interaction['excluded_unbalanced_lengths']}")
    print(
        f"   Slopes per +10 chunks -> Gap(EM): {interaction['gap_slope_per_10_chunks']} | "
        f"Gap(F1): {interaction['gap_f1_slope_per_10_chunks']} | "
        f"EndDecay(EM): {interaction['end_decay_slope_per_10_chunks']} | "
        f"MeanEM(all): {interaction['mean_em_slope_per_10_chunks']}\n"
    )
    for row in interaction["by_context_length"]:
        print(
            f"   {row['context_length_chunks']:>2} chunks | cases={row['n_unique_cases']} | "
            f"EM={row['mean_em']:.4f} CI95={row['mean_em_ci95']} | "
            f"F1={row['mean_f1']:.4f} CI95={row['mean_f1_ci95']} | "
            f"balanced={row['bin_balanced']} | Gap(EM)={row['edge_to_middle_gap_em']} | "
            f"PromptToks(med/mean)={row['prompt_tokens_stats']['median']}/{row['prompt_tokens_stats']['mean']}"
        )

    # 2. Paired Context-Length Comparison (e.g., 20 vs 40 chunks)
    paired = paired_context_length_comparison(
        results,
        length_a=args.length_a,
        length_b=args.length_b,
        strategy=args.strategy,
    )
    print(f"\n2. Paired Context-Length Comparison ({args.length_b} vs {args.length_a} chunks: Delta_i = Score_{args.length_b},i - Score_{args.length_a},i)")
    print(json.dumps(paired, indent=2))

    # 3. Case-Aggregated Error Analysis by Question Category (no pseudoreplication)
    cats = compute_error_analysis_by_category(results)
    print("\n3. Case-Aggregated Error Analysis by Question Category (Unique QA Cases)")
    print(json.dumps(cats, indent=2))

    # 4. Detailed Audit of Target Category (default: location_entity)
    target_cat = args.audit_category
    cat_cases = defaultdict(list)
    for r in results:
        cat = r.question_category or classify_question_category(r.question, r.gold_answer, r.metadata)
        if cat == target_cat:
            cat_cases[r.case_id].append(r)

    print(f"\n4. Detailed Audit of '{target_cat}' Questions ({len(cat_cases)} unique case(s))")
    for cid, rows in sorted(cat_cases.items()):
        q = rows[0].question
        gold = rows[0].gold_answer
        mean_em = sum(r.answer_exact_match for r in rows) / len(rows)
        mean_f1 = sum(r.answer_f1 for r in rows) / len(rows)
        pred_counts = Counter(r.predicted_answer for r in rows)
        print(f"\n   Case: {cid} | Calls: {len(rows)} | Mean EM: {mean_em:.3f} | Mean F1: {mean_f1:.3f}")
        print(f"   Question: {q}")
        print(f"   Gold Answer: {gold!r}")
        print(f"   Predicted Answers (top 5): {pred_counts.most_common(5)}")


if __name__ == "__main__":
    main()
