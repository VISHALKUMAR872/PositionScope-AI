"""Run a reproducible large-scale position-bias study with rate limiting, resume, and repeat variance.

Usage (Ollama local):
    PYTHONPATH=src python scripts/run_empirical_study.py \
      --dataset hotpotqa_test --provider ollama --model qwen2.5:7b \
      --cases 50 --context-lengths 5 10 20 40 --workers 2 --out-dir data/empirical_results

Usage (OpenAI-compatible / Groq / NVIDIA NIM with rate limiting & repeat runs):
    PYTHONPATH=src python scripts/run_empirical_study.py \
      --dataset hotpotqa_test --provider openai_compatible --model llama-3.1-8b-instant \
      --cases 200 --context-lengths 20 --workers 2 --rpm 25 --repeats 2 \
      --out-dir data/empirical_results
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path


def _safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")

from positionscope.config import AppConfig
from positionscope.context import TokenCounter
from positionscope.evaluation import compute_error_analysis_by_category, compute_grouped_summaries, compute_position_bias_summary, compute_position_x_length_interaction
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import create_provider
from positionscope.reporting import generate_pdf_report_bytes, results_to_csv_string, results_to_json_string
from positionscope.schemas import ExperimentConfig
from positionscope.schemas.experiments import VALID_PROMPT_TEMPLATES


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute large-scale empirical PositionScope AI study")
    parser.add_argument("--dataset", required=True, help="Held-out test dataset_id (e.g., hotpotqa_test)")
    parser.add_argument("--provider", required=True, choices=["ollama", "openai_compatible", "mock"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[20])
    parser.add_argument("--strategies", nargs="+", default=["baseline_order", "balanced_edge", "random_order"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rpm", type=float, default=None, help="Token-bucket requests per minute cap")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat runs to measure hosted-model variance")
    parser.add_argument("--resume-run-id", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0 for greedy decoding).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluation-mode",
        default="controlled_oracle",
        choices=["controlled_oracle", "end_to_end_rag"],
        help="controlled_oracle (Mode A) or end_to_end_rag (Mode B optimal-k sweep).",
    )
    parser.add_argument(
        "--retrieval-method",
        default="bm25",
        choices=["bm25", "tfidf_cosine", "dense", "hybrid"],
        help="Retriever used when --evaluation-mode end_to_end_rag.",
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        default=None,
        help="Optional fixed top-k for Mode B (defaults to each value in --context-lengths).",
    )
    parser.add_argument(
        "--distractor-mode",
        default="hard_negative",
        choices=["hard_negative", "low_relevance_padding", "neutral_filler"],
        help="Control distractor competition vs pure context-length padding.",
    )
    parser.add_argument(
        "--max-hard-distractors",
        type=int,
        default=None,
        help="Fixed hard-distractor count when --distractor-mode neutral_filler is used (default 8).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=None,
        help="Fix Ollama num_ctx across all context lengths (e.g., 16384) to eliminate num_ctx confounding.",
    )
    parser.add_argument(
        "--prompt-template",
        default="default",
        choices=list(VALID_PROMPT_TEMPLATES),
        help="Prompt template variant for question-placement and forced-answer robustness.",
    )
    parser.add_argument("--allow-fallback-tokenizer", action="store_true")
    parser.add_argument("--out-dir", type=str, default="data/empirical_results")
    args = parser.parse_args()

    tc = TokenCounter(prefer_tiktoken=True)
    if tc.method_name != "tiktoken_cl100k_base" and not args.allow_fallback_tokenizer:
        raise SystemExit(
            "tiktoken is required for exact token-position reporting. "
            "Install `pip install tiktoken` or pass --allow-fallback-tokenizer."
        )

    cfg = AppConfig.from_env()
    repo = Repository(Database(cfg.db_path))
    provider = create_provider(args.provider, cfg)
    ok, msg = provider.check_health(model=args.model)
    if not ok:
        raise SystemExit(f"Provider health check failed: {msg}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repeat_ems = []

    for rep in range(args.repeats):
        mode_tag = f"modeB_{args.retrieval_method}" if args.evaluation_mode == "end_to_end_rag" else args.distractor_mode
        exp_cfg = ExperimentConfig(
            experiment_name=(
                f"{args.dataset}_{_safe_slug(args.model)}_{mode_tag}"
                + (f"_{args.prompt_template}" if args.prompt_template != "default" else "")
                + f"_rep{rep + 1}"
            ),
            dataset_id=args.dataset,
            evaluation_mode=args.evaluation_mode,
            retrieval_method=args.retrieval_method,
            retrieval_top_k=args.retrieval_top_k,
            provider=args.provider,
            model=args.model,
            temperature=args.temperature,
            max_output_tokens=256,
            context_lengths=args.context_lengths,
            position_bins=[0, 25, 50, 75, 100],
            strategies=args.strategies,
            random_seed=args.seed,
            max_cases=args.cases,
            max_workers=args.workers,
            requests_per_minute=args.rpm,
            distractor_mode=args.distractor_mode,
            max_hard_distractors=args.max_hard_distractors,
            num_ctx=args.num_ctx,
            prompt_template=args.prompt_template,
        )
        runner = ExperimentRunner(repo, provider, index_cache_dir=cfg.data_dir / "indexes")
        run_rec, results = runner.run(
            exp_cfg,
            resume_run_id=args.resume_run_id if rep == 0 else None,
            on_progress=lambda d, t, r: print(f"[{d}/{t}] {r.case_id if r else ''} status={r.status if r else ''}", end="\r"),
        )
        print()
        pos_sum = compute_position_bias_summary(results)
        grouped = compute_grouped_summaries(results)
        completed = [r for r in results if r.status == "completed"]
        mean_em = sum(r.answer_exact_match for r in completed) / max(len(completed), 1)
        repeat_ems.append(round(mean_em, 6))

        tpl_suffix = f"_{args.prompt_template}" if args.prompt_template != "default" else ""
        prefix = f"{run_rec.run_id}_{_safe_slug(args.model)}{tpl_suffix}"
        (out_dir / f"{prefix}.csv").write_text(results_to_csv_string(results), encoding="utf-8")
        (out_dir / f"{prefix}.json").write_text(results_to_json_string(run_rec, results), encoding="utf-8")
        (out_dir / f"{prefix}.pdf").write_bytes(generate_pdf_report_bytes(run_rec, results))
        interaction = compute_position_x_length_interaction(results)
        categories = compute_error_analysis_by_category(results)
        digest_str = f" | Digest={str(run_rec.model_digest)[:12]}" if run_rec.model_digest else ""
        print(f"Saved {prefix}.{{csv,json,pdf}} | EM={mean_em:.4f} | Gap={pos_sum['edge_to_middle_gap_em']}{digest_str}")
        print(json.dumps(grouped, indent=2))
        if len(interaction["by_context_length"]) >= 2:
            print("\nPosition x Context-Length Interaction:")
            print(json.dumps(interaction, indent=2))
        print("\nError Analysis by Question Category:")
        print(json.dumps(categories, indent=2))

    if len(repeat_ems) > 1:
        print(
            f"\nRepeat-run variance across {len(repeat_ems)} identical runs: "
            f"EMs={repeat_ems}, stdev={statistics.stdev(repeat_ems):.6f}"
        )


if __name__ == "__main__":
    main()
