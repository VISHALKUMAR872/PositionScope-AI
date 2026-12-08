"""P0/P1 Zero-LLM Audit:
1. Position-standardized neutral-expansion interaction (interior bins 25/50/75, strict |delta_pos|<=0.03, per-bin)
2. Five-bin position curves with case-clustered 95% bootstrap CIs (B=10,000)
3. Full rendered-prompt SHA-256 manifest hashes verifying bit-for-bit input identity across models

Usage:
    $env:PYTHONPATH="src"
    python scripts/analyze_position_standardized.py \
      --base-a run_29090f521fd2 --neut-a run_3b46ffb2b85c --label-a qwen3.5:4b \
      --base-b run_b61052715f58 --neut-b run_5bd61ce024dd --label-b llama3.2:3b
"""

from __future__ import annotations

import argparse
import hashlib
import json

from positionscope.config import AppConfig
from positionscope.evaluation import (
    compute_position_bias_summary,
    position_standardized_ablation_interaction,
)
from positionscope.persistence import Database, Repository


def _rendered_manifest_hash(results) -> dict:
    """Compute a deterministic SHA-256 manifest over sorted (case_id, len, req_pos, sha256(rendered_context))."""
    items = []
    missing = 0
    for r in results:
        if r.status != "completed":
            continue
        if r.rendered_context is None:
            missing += 1
            continue
        h = hashlib.sha256(r.rendered_context.encode("utf-8")).hexdigest()
        items.append((r.case_id, r.context_length_chunks, r.requested_position, h))
    items.sort(key=lambda t: (t[0], t[1], -1 if t[2] is None else t[2]))
    manifest_str = "\n".join(f"{c}|{l}|{p}|{h}" for c, l, p, h in items)
    return {
        "n_hashed_contexts": len(items),
        "missing_rendered_context": missing,
        "manifest_sha256": hashlib.sha256(manifest_str.encode("utf-8")).hexdigest() if items else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Position-standardized interaction, 5-bin CIs, and rendered-prompt hashes")
    parser.add_argument("--base-a", required=True)
    parser.add_argument("--neut-a", required=True)
    parser.add_argument("--label-a", default="qwen3.5:4b")
    parser.add_argument("--base-b", required=True)
    parser.add_argument("--neut-b", required=True)
    parser.add_argument("--label-b", default="llama3.2:3b")
    parser.add_argument("--max-pos-diff", type=float, default=0.03)
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))

    # Load WITH blobs so we can compute exact rendered-prompt SHA-256 manifests
    base_a = repo.get_results_for_run(args.base_a, include_blobs=True)
    neut_a = repo.get_results_for_run(args.neut_a, include_blobs=True)
    base_b = repo.get_results_for_run(args.base_b, include_blobs=True)
    neut_b = repo.get_results_for_run(args.neut_b, include_blobs=True)

    print("=== 1. Position-Standardized Neutral-Expansion Interaction (B=10,000, R=10,000) ===")
    pos_std = position_standardized_ablation_interaction(
        base_a, neut_a, base_b, neut_b,
        label_a=args.label_a, label_b=args.label_b,
        max_actual_pos_diff=args.max_pos_diff,
    )
    print(json.dumps(pos_std, indent=2))

    print("\n=== 2. Five-Bin Position Curves with Case-Clustered 95% Bootstrap CIs ===")
    curves = {}
    for label, rows in ((args.label_a, base_a), (args.label_b, base_b)):
        curves[label] = {}
        for ctx_len in sorted({r.context_length_chunks for r in rows if r.status == "completed"}):
            sub = [r for r in rows if r.status == "completed" and r.context_length_chunks == ctx_len]
            ps = compute_position_bias_summary(sub)
            curves[label][str(ctx_len)] = {
                "counts_by_bin": ps["counts_by_bin"],
                "em_by_bin": ps["em_by_bin"],
                "em_ci95_by_bin": ps["em_ci95_by_bin"],
                "f1_by_bin": ps["f1_by_bin"],
                "f1_ci95_by_bin": ps["f1_ci95_by_bin"],
            }
    print(json.dumps(curves, indent=2))

    print("\n=== 3. Full Rendered-Prompt SHA-256 Manifests (Input Identity Proof) ===")
    manifests = {
        f"{args.label_a}_baseline ({args.base_a})": _rendered_manifest_hash(base_a),
        f"{args.label_b}_baseline ({args.base_b})": _rendered_manifest_hash(base_b),
        f"{args.label_a}_neutral ({args.neut_a})": _rendered_manifest_hash(neut_a),
        f"{args.label_b}_neutral ({args.neut_b})": _rendered_manifest_hash(neut_b),
    }
    manifests["baseline_manifests_identical"] = (
        manifests[f"{args.label_a}_baseline ({args.base_a})"]["manifest_sha256"]
        == manifests[f"{args.label_b}_baseline ({args.base_b})"]["manifest_sha256"]
    )
    manifests["neutral_manifests_identical"] = (
        manifests[f"{args.label_a}_neutral ({args.neut_a})"]["manifest_sha256"]
        == manifests[f"{args.label_b}_neutral ({args.neut_b})"]["manifest_sha256"]
    )
    print(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    main()
