"""Run P0/P1 v19 statistical analysis: true TOST equivalence, direct paired cross-model
ceiling-normalized inference, and full throughput + CPU/GPU execution allocation telemetry.

Usage:
    PYTHONPATH=src python scripts/analyze_v19_ceilings_and_tost.py \
      --base-a run_29090f521fd2 --neut-a run_3b46ffb2b85c --ceil-a run_a01663f712f2 --lowr-a run_bcf191698cc7 --label-a qwen3.5:4b \
      --base-b run_b61052715f58 --neut-b run_5bd61ce024dd --ceil-b run_9f62d2131080 --lowr-b run_845a574f0463 --label-b llama3.2:3b
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Sequence

from positionscope.config import AppConfig
from positionscope.evaluation import (
    compute_ceiling_normalized_metrics,
    paired_cross_model_ceiling_comparison,
    summarize_throughput_distribution,
    tost_paired_equivalence,
)
from positionscope.persistence import Database, Repository
from positionscope.schemas import TestCaseResult


def _case_means(rows: Sequence[TestCaseResult], metric: str) -> Dict[str, float]:
    by_case: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        if r.status == "completed":
            by_case[r.case_id].append(float(getattr(r, metric)))
    return {cid: sum(v) / len(v) for cid, v in by_case.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="PositionScope AI v19 TOST, Cross-Model Ceiling, & Throughput Analysis")
    parser.add_argument("--base-a", required=True)
    parser.add_argument("--neut-a", required=True)
    parser.add_argument("--ceil-a", required=True)
    parser.add_argument("--lowr-a", required=True)
    parser.add_argument("--matched-lowr-a", default=None, help="Optional 8-hard token-matched natural filler run for Model A")
    parser.add_argument("--label-a", default="qwen3.5:4b")

    parser.add_argument("--base-b", required=True)
    parser.add_argument("--neut-b", required=True)
    parser.add_argument("--ceil-b", required=True)
    parser.add_argument("--lowr-b", required=True)
    parser.add_argument("--matched-lowr-b", default=None, help="Optional 8-hard token-matched natural filler run for Model B")
    parser.add_argument("--label-b", default="llama3.2:3b")

    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo = Repository(Database(AppConfig.from_env().db_path))

    def _load(run_id: str) -> List[TestCaseResult]:
        return repo.get_results_for_run(run_id)

    base_a, neut_a, ceil_a, lowr_a = _load(args.base_a), _load(args.neut_a), _load(args.ceil_a), _load(args.lowr_a)
    base_b, neut_b, ceil_b, lowr_b = _load(args.base_b), _load(args.neut_b), _load(args.ceil_b), _load(args.lowr_b)

    cb_a = [r for r in ceil_a if r.strategy == "closed_book"]
    go_a = [r for r in ceil_a if r.strategy == "gold_only"]
    cb_b = [r for r in ceil_b if r.strategy == "closed_book"]
    go_b = [r for r in ceil_b if r.strategy == "gold_only"]

    hard40_a = [r for r in base_a if r.context_length_chunks == 40]
    hard40_b = [r for r in base_b if r.context_length_chunks == 40]

    conds_a: Dict[str, Sequence[TestCaseResult]] = {
        "40_hard": hard40_a,
        "40_neutral": neut_a,
        "40_low_relevance": lowr_a,
    }
    conds_b: Dict[str, Sequence[TestCaseResult]] = {
        "40_hard": hard40_b,
        "40_neutral": neut_b,
        "40_low_relevance": lowr_b,
    }
    if args.matched_lowr_a and args.matched_lowr_b:
        conds_a["40_low_relevance_matched8"] = _load(args.matched_lowr_a)
        conds_b["40_low_relevance_matched8"] = _load(args.matched_lowr_b)

    # 1. Direct paired cross-model inference across all 40-chunk conditions (raw + ceiling-normalized)
    cross_model = paired_cross_model_ceiling_comparison(
        conditions_a=conds_a,
        closed_book_a=cb_a,
        gold_only_a=go_a,
        conditions_b=conds_b,
        closed_book_b=cb_b,
        gold_only_b=go_b,
        label_a=args.label_a,
        label_b=args.label_b,
        seed=args.seed,
    )

    # 2. Proper TOST Equivalence Tests (low_relevance_padding minus neutral_filler)
    tost_report = {}
    for lbl, r_neut, r_lowr, r_ml in [
        (args.label_a, neut_a, lowr_a, conds_a.get("40_low_relevance_matched8")),
        (args.label_b, neut_b, lowr_b, conds_b.get("40_low_relevance_matched8")),
    ]:
        entry = {}
        for comp_name, r_target in [("lowr_0hard_minus_neut8", r_lowr)] + (
            [("lowr_matched8_minus_neut8", r_ml)] if r_ml is not None else []
        ):
            comp_res = {}
            for m_key, attr in [("em", "answer_exact_match"), ("f1", "answer_f1")]:
                mn = _case_means(r_neut, attr)
                ml = _case_means(r_target, attr)
                common = sorted(set(mn) & set(ml))
                diffs = [ml[c] - mn[c] for c in common]
                comp_res[m_key] = tost_paired_equivalence(
                    diffs, margin=args.margin, alpha=args.alpha, seed=args.seed
                )
            entry[comp_name] = comp_res
        tost_report[lbl] = entry

    # 3. Per-model ceiling-normalized summaries + full throughput & hardware/VRAM allocation
    telemetry = {}
    for lbl, r_lowr, lowr_id, cb, go, h40 in [
        (args.label_a, lowr_a, args.lowr_a, cb_a, go_a, hard40_a),
        (args.label_b, lowr_b, args.lowr_b, cb_b, go_b, hard40_b),
    ]:
        run_rec = repo.get_experiment_run(lowr_id)
        telemetry[lbl] = {
            "hardware": (run_rec.model_metadata or {}).get("hardware") if run_rec else None,
            "runtime_allocation": (run_rec.model_metadata or {}).get("runtime_allocation") if run_rec else None,
            "throughput_40_lowr": summarize_throughput_distribution(r_lowr),
            "ceiling_40_hard": compute_ceiling_normalized_metrics(h40, cb, go, seed=args.seed),
            "ceiling_40_lowr": compute_ceiling_normalized_metrics(r_lowr, cb, go, seed=args.seed),
        }

    print(
        json.dumps(
            {
                "cross_model_paired_40_chunk_inference": cross_model,
                "tost_equivalence_tests": tost_report,
                "hardware_and_throughput_telemetry": telemetry,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
