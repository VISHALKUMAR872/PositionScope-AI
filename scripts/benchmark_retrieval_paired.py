"""Paired statistical retrieval benchmark on a saved PositionScope AI dataset (e.g., 10k-passage hotpotqa_test).

Computes per-query Recall@5 and Recall@10 across retrievers with:
  - 95% query-level percentile bootstrap CIs (B = 10,000)
  - Pairwise paired sign-flip permutation tests (R = 10,000)
  - Holm-Bonferroni multiple-comparison adjustment across all pairs

Usage:
    $env:PYTHONPATH="src"
    python scripts/benchmark_retrieval_paired.py --dataset hotpotqa_test --methods bm25 tfidf_cosine dense hybrid
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from typing import Dict, List

from positionscope.config import AppConfig
from positionscope.evaluation import (
    bootstrap_mean_ci,
    holm_bonferroni,
    paired_permutation_p_value,
    retrieval_recall_at_k,
)
from positionscope.persistence import Database, Repository
from positionscope.retrieval import create_retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired statistical retrieval benchmark")
    parser.add_argument("--dataset", default="hotpotqa_test")
    parser.add_argument("--methods", nargs="+", default=["bm25", "tfidf_cosine", "dense", "hybrid"])
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))
    chunks = repo.get_chunks_for_dataset(args.dataset)
    cases = sorted(repo.get_cases_for_dataset(args.dataset), key=lambda c: c.case_id)[: args.max_queries]
    if not chunks or not cases:
        raise SystemExit(f"Dataset '{args.dataset}' has no chunks or cases in {cfg.db_path}")

    print(f"Benchmarking {len(args.methods)} retrievers on {len(chunks):,} passages, {len(cases)} queries...\n")

    per_method_r5: Dict[str, List[float]] = {}
    per_method_r10: Dict[str, List[float]] = {}
    summaries = []

    for method in args.methods:
        retriever = create_retriever(method, chunks, cache_dir=cfg.data_dir / "indexes")
        r5_scores: List[float] = []
        r10_scores: List[float] = []
        latencies_ms: List[float] = []
        for case in cases:
            qt0 = time.perf_counter()
            hits = retriever.retrieve(case.question, top_k=10)
            latencies_ms.append((time.perf_counter() - qt0) * 1000.0)
            ids = [h.chunk.chunk_id for h in hits]
            r5 = retrieval_recall_at_k(ids[:5], case.evidence_ids)
            r10 = retrieval_recall_at_k(ids[:10], case.evidence_ids)
            if r5 is not None and r10 is not None:
                r5_scores.append(r5)
                r10_scores.append(r10)
        per_method_r5[method] = r5_scores
        per_method_r10[method] = r10_scores
        lats = sorted(latencies_ms)
        n_l = len(lats)
        p50 = round(lats[n_l // 2], 2) if n_l else None
        p95 = round(lats[min(n_l - 1, int(0.95 * (n_l - 1)))], 2) if n_l else None
        mean_l = round(sum(lats) / n_l, 2) if n_l else None

        summaries.append(
            {
                "method": method,
                "n_queries": len(r5_scores),
                "recall_at_5": round(sum(r5_scores) / max(len(r5_scores), 1), 6),
                "recall_at_5_ci95": bootstrap_mean_ci(r5_scores, seed=args.seed),
                "recall_at_10": round(sum(r10_scores) / max(len(r10_scores), 1), 6),
                "recall_at_10_ci95": bootstrap_mean_ci(r10_scores, seed=args.seed),
                "mean_latency_ms": mean_l,
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
            }
        )

    print("=== Per-Retriever Recall@5 & Recall@10 with 95% Query-Level Bootstrap CIs (B=10,000) ===")
    print(json.dumps(summaries, indent=2))

    pairs = []
    for ma, mb in itertools.combinations(args.methods, 2):
        diffs5 = [b - a for a, b in zip(per_method_r5[ma], per_method_r5[mb])]
        diffs10 = [b - a for a, b in zip(per_method_r10[ma], per_method_r10[mb])]
        pairs.append(
            {
                "method_a": ma,
                "method_b": mb,
                "n_queries": len(diffs5),
                "delta_r5_b_minus_a": round(sum(diffs5) / len(diffs5), 6),
                "delta_r5_ci95": bootstrap_mean_ci(diffs5, seed=args.seed),
                "r5_p_value": paired_permutation_p_value(diffs5, seed=args.seed),
                "delta_r10_b_minus_a": round(sum(diffs10) / len(diffs10), 6),
                "delta_r10_ci95": bootstrap_mean_ci(diffs10, seed=args.seed),
                "r10_p_value": paired_permutation_p_value(diffs10, seed=args.seed),
            }
        )

    if pairs:
        adj5 = holm_bonferroni([p["r5_p_value"] for p in pairs])
        adj10 = holm_bonferroni([p["r10_p_value"] for p in pairs])
        for row, p5, p10 in zip(pairs, adj5, adj10):
            row["r5_p_holm"] = p5
            row["r10_p_holm"] = p10

    print(f"\n=== Pairwise Paired Retrieval Comparisons (R=10,000, Holm-Bonferroni family size={len(pairs)} pairs per metric) ===")
    print(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
