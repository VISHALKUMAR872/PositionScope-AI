"""Mode B End-to-End Optimal-k Decomposition (P(gold retrieved) x P(correct | gold retrieved)).

Analyzes end_to_end_rag runs across k in {2, 3, 5, 10, 20, 40}, computes case-clustered
95% bootstrap CIs, identifies optimal k* per model/retriever, and runs paired comparisons
between k* and k=40.

Usage:
    PYTHONPATH=src python scripts/analyze_optimal_k.py \
      --dir data/empirical_results \
      --run-ids <run_id_qwen> <run_id_llama> <run_id_gemma> \
      --out-json data/empirical_results/v22_optimal_k.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from positionscope.evaluation.stats import (
    bootstrap_mean_ci,
    paired_permutation_p_value,
    tost_paired_equivalence,
)


def decompose_mode_b_run(rows: List[Dict[str, Any]], *, n_bootstrap: int = 10000, seed: int = 42) -> Dict[str, Any]:
    """Decompose Mode B rows by k = context_length_chunks into retrieval vs. reader accuracy."""
    by_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if str(r.get("status", "completed")) != "completed":
            continue
        k = int(float(r["context_length_chunks"]))
        by_k[k].append(r)

    summary_by_k: Dict[str, Any] = {}
    em_by_k_case: Dict[int, Dict[str, float]] = {}
    f1_by_k_case: Dict[int, Dict[str, float]] = {}

    for k in sorted(by_k.keys()):
        k_rows = by_k[k]
        n = len(k_rows)
        both_gold_rows = [r for r in k_rows if float(r.get("retrieval_recall_at_k") or 0.0) >= 0.999]
        any_gold_rows = [r for r in k_rows if float(r.get("retrieval_recall_at_k") or 0.0) > 0.0]
        miss_rows = [r for r in k_rows if float(r.get("retrieval_recall_at_k") or 0.0) < 0.999]

        case_em = {str(r["case_id"]): float(r.get("answer_exact_match") or 0.0) for r in k_rows}
        case_f1 = {str(r["case_id"]): float(r.get("answer_f1") or 0.0) for r in k_rows}
        em_by_k_case[k] = case_em
        f1_by_k_case[k] = case_f1

        em_vals = list(case_em.values())
        f1_vals = list(case_f1.values())
        em_ci = bootstrap_mean_ci(em_vals, n_bootstrap=n_bootstrap, seed=seed, min_samples=5)
        f1_ci = bootstrap_mean_ci(f1_vals, n_bootstrap=n_bootstrap, seed=seed, min_samples=5)

        p_both = len(both_gold_rows) / max(n, 1)
        p_any = len(any_gold_rows) / max(n, 1)
        em_given_both = (
            sum(float(r.get("answer_exact_match") or 0.0) for r in both_gold_rows) / len(both_gold_rows)
            if both_gold_rows
            else None
        )
        f1_given_both = (
            sum(float(r.get("answer_f1") or 0.0) for r in both_gold_rows) / len(both_gold_rows)
            if both_gold_rows
            else None
        )
        em_given_miss = (
            sum(float(r.get("answer_exact_match") or 0.0) for r in miss_rows) / len(miss_rows)
            if miss_rows
            else None
        )

        summary_by_k[str(k)] = {
            "k": k,
            "n_cases": n,
            "mean_em": round(sum(em_vals) / max(n, 1), 6),
            "mean_em_ci95": list(em_ci) if em_ci else None,
            "mean_f1": round(sum(f1_vals) / max(n, 1), 6),
            "mean_f1_ci95": list(f1_ci) if f1_ci else None,
            "p_both_gold_retrieved": round(p_both, 6),
            "p_any_gold_retrieved": round(p_any, 6),
            "n_both_gold_retrieved": len(both_gold_rows),
            "em_given_both_gold": round(em_given_both, 6) if em_given_both is not None else None,
            "f1_given_both_gold": round(f1_given_both, 6) if f1_given_both is not None else None,
            "em_given_not_both_gold": round(em_given_miss, 6) if em_given_miss is not None else None,
        }

    ks = sorted(by_k.keys())
    opt_k_em = max(ks, key=lambda k: summary_by_k[str(k)]["mean_em"]) if ks else None
    opt_k_f1 = max(ks, key=lambda k: summary_by_k[str(k)]["mean_f1"]) if ks else None

    opt_vs_max: Dict[str, Any] = {}
    if opt_k_f1 is not None and ks and opt_k_f1 != ks[-1]:
        k_max = ks[-1]
        shared = sorted(set(f1_by_k_case[opt_k_f1]) & set(f1_by_k_case[k_max]))
        a_f1 = [f1_by_k_case[opt_k_f1][c] for c in shared]
        b_f1 = [f1_by_k_case[k_max][c] for c in shared]
        diffs = [x - y for x, y in zip(a_f1, b_f1)]
        ci = bootstrap_mean_ci(diffs, n_bootstrap=n_bootstrap, seed=seed, min_samples=5)
        pval = paired_permutation_p_value(diffs, n_permutations=n_bootstrap, seed=seed)
        opt_vs_max = {
            "comparison": f"k={opt_k_f1} minus k={k_max}",
            "n_paired": len(shared),
            "mean_f1_diff": round(sum(diffs) / max(len(diffs), 1), 6),
            "ci95": list(ci) if ci else None,
            "p_value": pval,
            "tost_005": tost_paired_equivalence(diffs, margin=0.05),
        }

    return {
        "optimal_k_em": opt_k_em,
        "optimal_k_f1": opt_k_f1,
        "by_k": summary_by_k,
        "optimal_vs_max_k_f1": opt_vs_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Mode B end-to-end optimal-k curves")
    parser.add_argument("--dir", type=str, default="data/empirical_results")
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.dir)
    out: Dict[str, Any] = {}
    for rid in args.run_ids:
        matches = sorted(data_dir.glob(f"{rid}*.json"))
        if not matches:
            raise FileNotFoundError(f"No JSON found for {rid} in {data_dir}")
        payload = json.loads(matches[0].read_text(encoding="utf-8"))
        meta = payload.get("run", {})
        dec = decompose_mode_b_run(payload["results"])
        out[rid] = {"model": meta.get("model"), "experiment_name": meta.get("experiment_name"), **dec}

        print(f"\n=== {rid} ({meta.get('model')}) | optimal k* EM={dec['optimal_k_em']} F1={dec['optimal_k_f1']} ===")
        for k_str, st in dec["by_k"].items():
            eg = f"{st['em_given_both_gold']:.3f}" if st["em_given_both_gold"] is not None else "N/A"
            print(
                f"  k={int(k_str):2d} (n={st['n_cases']:3d}) | EM={st['mean_em']:.3f} F1={st['mean_f1']:.3f} | "
                f"P(BothGold)={st['p_both_gold_retrieved']:.3f} | P(Correct|BothGold)={eg}"
            )
        if dec["optimal_vs_max_k_f1"]:
            c = dec["optimal_vs_max_k_f1"]
            print(f"  Paired {c['comparison']}: F1 diff={c['mean_f1_diff']:+.3f} CI95={c['ci95']} p={c['p_value']:.4f}")

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved optimal-k decomposition to {p}")


if __name__ == "__main__":
    main()
