"""Paired case-level Context-Length vs. Distractor-Competition ablation & inference config audit.

Computes over identical paired QA cases i:
  1. Length effect:      Score(40, neutral, i) - Score(10, i)
  2. Competition effect: Score(40, hard, i)    - Score(40, neutral, i)
  3. Total effect:       Score(40, hard, i)    - Score(10, i)
with 95% percentile bootstrap CIs (B=10,000) and two-sided paired sign-flip permutation
p-values (R=10,000) for both Exact Match and Token F1, plus full inference configuration metadata.

Usage:
    $env:PYTHONPATH="src"
    python scripts/analyze_ablation.py --baseline-run run_a99c2e875901 --neutral-run run_7e55ca498ed4 --config-runs run_634a20d0f829 run_a99c2e875901 run_7e55ca498ed4
"""

from __future__ import annotations

import argparse
import json
import subprocess

from positionscope.config import AppConfig
from positionscope.evaluation import paired_ablation_decomposition, verify_ablation_alignment
from positionscope.persistence import Database, Repository


def _detect_local_ollama_version() -> str:
    try:
        out = subprocess.check_output(["ollama", "--version"], text=True, timeout=5).strip()
        return out
    except Exception:
        return "unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired ablation decomposition & inference config audit")
    parser.add_argument("--baseline-run", required=True, help="Run ID containing short (10) & long hard-negative (40) results")
    parser.add_argument("--neutral-run", required=True, help="Run ID containing long neutral-filler (40) results")
    parser.add_argument("--short-length", type=int, default=10)
    parser.add_argument("--long-length", type=int, default=40)
    parser.add_argument("--strategy", default=None)
    parser.add_argument("--config-runs", nargs="*", default=[], help="Optional run IDs to print full inference config table")
    args = parser.parse_args()

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))

    base_res = repo.get_results_for_run(args.baseline_run, include_blobs=False)
    neut_res = repo.get_results_for_run(args.neutral_run, include_blobs=False)

    decomp = paired_ablation_decomposition(
        base_res,
        neut_res,
        short_length=args.short_length,
        long_length=args.long_length,
        strategy=args.strategy,
    )
    print("=== Paired Context-Length vs. Distractor-Competition Ablation (B=10,000, R=10,000) ===")
    print(json.dumps(decomp, indent=2))

    align = verify_ablation_alignment(
        base_res,
        neut_res,
        short_length=args.short_length,
        long_length=args.long_length,
        strategy=args.strategy,
    )
    print("\n=== Ablation Causal Alignment & Prompt-Token Distribution Audit ===")
    print(json.dumps(align, indent=2))

    run_ids = args.config_runs or [args.baseline_run, args.neutral_run]
    print(f"\n=== Exact Model & Inference Configuration Audit (Local CLI: {_detect_local_ollama_version()}) ===")
    for rid in run_ids:
        run = repo.get_experiment_run(rid)
        if run is None:
            print(f"  {rid}: NOT FOUND")
            continue
        c = run.config_json or {}
        m = run.model_metadata or {}
        print(
            json.dumps(
                {
                    "run_id": run.run_id,
                    "model": run.model,
                    "model_digest": run.model_digest,
                    "parameter_size": m.get("parameter_size"),
                    "quantization_level": m.get("quantization_level"),
                    "ollama_version": m.get("ollama_version") or _detect_local_ollama_version(),
                    "temperature": c.get("temperature"),
                    "seed": c.get("random_seed"),
                    "max_output_tokens": c.get("max_output_tokens"),
                    "response_format": m.get("response_format", "json"),
                    "weight_format": m.get("format"),
                    "think": m.get("think", False),
                    "num_ctx_policy": f"fixed ({c.get('num_ctx')})" if c.get("num_ctx") else "dynamic (8192 for <=7k approx tokens, 16384 for <=15k, 32768 above)",
                    "prompt_version": run.prompt_version,
                    "prompt_hash": run.prompt_hash,
                    "distractor_mode": c.get("distractor_mode", "hard_negative"),
                    "max_hard_distractors": c.get("max_hard_distractors"),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
