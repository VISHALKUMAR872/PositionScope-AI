"""Command-line entry point for seeding the synthetic dataset and running demo experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from positionscope.config import AppConfig
from positionscope.datasets import generate_synthetic_benchmark
from positionscope.evaluation import compute_grouped_summaries
from positionscope.experiments import ExperimentRunner
from positionscope.persistence import Database, Repository
from positionscope.providers import create_provider
from positionscope.reporting import results_to_csv_string, results_to_json_string
from positionscope.schemas import ExperimentConfig


def ensure_builtin_dataset(repo: Repository, *, seed: int = 42, num_cases: int = 30) -> str:
    dataset_id = "synthetic_v1"
    if repo.get_dataset(dataset_id) is None:
        doc, chunks, dataset, cases = generate_synthetic_benchmark(
            dataset_id=dataset_id, num_cases=num_cases, seed=seed
        )
        repo.save_document(doc, chunks)
        repo.save_dataset(dataset, cases, [c.chunk_id for c in chunks])
    return dataset_id


def run_demo_experiment(
    *,
    export_dir: Path | None = None,
    cases: int = 5,
    context_length: int = 10,
    seed: int = 42,
) -> None:
    cfg = AppConfig.from_env()
    db = Database(cfg.db_path)
    repo = Repository(db)
    dataset_id = ensure_builtin_dataset(repo, seed=seed)

    exp_cfg = ExperimentConfig(
        experiment_name="mock_demo_position_sensitivity",
        dataset_id=dataset_id,
        evaluation_mode="controlled_oracle",
        provider="mock",
        model="mock-position-v1",
        temperature=0.0,
        max_output_tokens=256,
        context_lengths=[context_length],
        position_bins=[0, 25, 50, 75, 100],
        strategies=["baseline_order", "balanced_edge", "random_order"],
        random_seed=seed,
        max_cases=cases,
    )
    provider = create_provider("mock", cfg)
    runner = ExperimentRunner(repo, provider)
    run_rec, results = runner.run(exp_cfg)

    print(f"Completed mock experiment run_id={run_rec.run_id} ({len(results)} records)")
    print("WARNING: Mock provider output is synthetic and for workflow verification only.")
    for grp in compute_grouped_summaries(results):
        print(
            f"  strategy={grp['strategy']:24s} len={grp['context_length_chunks']:2d} "
            f"EM={grp['mean_em']} F1={grp['mean_f1']} gap_EM={grp['edge_to_middle_gap_em']}"
        )

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "sample_mock_experiment_results.csv").write_text(
            results_to_csv_string(results), encoding="utf-8"
        )
        (export_dir / "sample_mock_experiment_results.json").write_text(
            results_to_json_string(run_rec, results), encoding="utf-8"
        )
        print(f"Exported sample CSV and JSON to {export_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PositionScope AI CLI")
    parser.add_argument("--demo", action="store_true", help="Run the offline mock-provider demo")
    parser.add_argument("--cases", type=int, default=5, help="Number of benchmark cases")
    parser.add_argument("--context-length", type=int, default=10, help="Context length in chunks")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--export-dir", type=str, default=None, help="Directory for CSV/JSON export")
    args = parser.parse_args()

    if args.demo:
        run_demo_experiment(
            export_dir=Path(args.export_dir) if args.export_dir else None,
            cases=args.cases,
            context_length=args.context_length,
            seed=args.seed,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
