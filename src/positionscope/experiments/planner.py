"""Experiment planner: validates configurations, counts calls, and estimates tokens."""

from __future__ import annotations

import math
from typing import List, Sequence

from positionscope.datasets.validator import validate_dataset
from positionscope.schemas import BenchmarkCase, ChunkRecord, ExperimentConfig, ExperimentPlan


def select_cases(
    cases: Sequence[BenchmarkCase],
    *,
    max_cases: int | None,
) -> List[BenchmarkCase]:
    """Deterministically select up to max_cases ordered by case_id."""
    ordered = sorted(cases, key=lambda c: c.case_id)
    if max_cases is not None and max_cases > 0:
        return ordered[:max_cases]
    return ordered


def positions_for_strategy(config: ExperimentConfig, strategy: str) -> List[int | None]:
    """Determine which position conditions apply for a given strategy and mode."""
    if strategy == "closed_book":
        return [None]
    if strategy == "gold_only":
        return [0]

    if config.evaluation_mode == "end_to_end_rag":
        return [None]

    # Controlled oracle mode:
    if strategy in ("baseline_order", "hierarchical"):
        return list(config.position_bins)
    if strategy == "balanced_edge":
        # balanced_edge deterministically places multi-evidence passages at both ends
        # (and single-evidence passages at edge_single_evidence_side), so sweeping both
        # 0 and 100 would execute duplicate identical prompts per case.
        return [0 if config.edge_single_evidence_side == "beginning" else 100]
    if strategy in ("oracle_relevance_first", "relevance_first"):
        return [0]
    if strategy == "random_order":
        return [None]
    return list(config.position_bins)


def plan_experiment(
    config: ExperimentConfig,
    cases: Sequence[BenchmarkCase],
    chunks: Sequence[ChunkRecord],
) -> ExperimentPlan:
    """Validate an experiment configuration and estimate calls and token budgets."""
    selected = select_cases(cases, max_cases=config.max_cases)
    validation = validate_dataset(
        config.dataset_id,
        selected,
        chunks,
        requested_context_lengths=config.context_lengths,
    )

    errors = [issue.message for issue in validation.errors]
    warnings = [issue.message for issue in validation.warnings]

    if not selected:
        errors.append("No benchmark cases selected for this experiment.")

    avg_chunk_tokens = (
        sum((c.token_count or max(1, c.character_count // 4)) for c in chunks) / max(len(chunks), 1)
    )

    total_conditions = 0
    estimated_calls = 0
    estimated_prompt_tokens = 0
    estimated_completion_tokens = 0

    for strategy in config.strategies:
        pos_list = positions_for_strategy(config, strategy)
        # closed_book (0-context) and gold_only (evidence-only) are length-invariant controls,
        # so they execute once per case rather than repeating across every context_length.
        effective_lengths = (
            [config.context_lengths[0]]
            if strategy in ("closed_book", "gold_only")
            else list(config.context_lengths)
        )
        for ctx_len in effective_lengths:
            n_cond = len(selected) * len(pos_list)
            total_conditions += n_cond
            if strategy == "hierarchical":
                groups = max(1, math.ceil(ctx_len / max(1, config.hierarchical_group_size)))
                calls_per_cond = groups + 1
            else:
                calls_per_cond = 1
            estimated_calls += n_cond * calls_per_cond
            if strategy == "closed_book":
                prompt_per_cond = 120
            elif strategy == "gold_only":
                prompt_per_cond = int((2 * avg_chunk_tokens) + 180)
            else:
                prompt_per_cond = int((ctx_len * avg_chunk_tokens) + 180)
            estimated_prompt_tokens += n_cond * prompt_per_cond
            estimated_completion_tokens += n_cond * calls_per_cond * min(config.max_output_tokens, 160)

    if estimated_calls > 100:
        warnings.append(
            f"Large run: {estimated_calls} planned model calls. Consider running a smoke test first."
        )
    if config.provider == "mock":
        warnings.append(
            "Using MockLLMProvider: outputs are synthetic and intended only for pipeline verification."
        )

    return ExperimentPlan(
        dataset_id=config.dataset_id,
        selected_case_count=len(selected),
        total_conditions=total_conditions,
        estimated_model_calls=estimated_calls,
        estimated_prompt_tokens=estimated_prompt_tokens,
        estimated_completion_tokens=estimated_completion_tokens,
        warnings=warnings,
        errors=errors,
        is_valid=len(errors) == 0,
    )


def build_smoke_test_config(base_config: ExperimentConfig) -> ExperimentConfig:
    """Create a fast, low-cost smoke test configuration from an existing config."""
    data = base_config.to_dict()
    data["experiment_name"] = f"{base_config.experiment_name}_smoke"
    data["max_cases"] = min(2, base_config.max_cases or 2)
    data["context_lengths"] = [min(base_config.context_lengths)]
    data["position_bins"] = [0, 50]
    data["strategies"] = base_config.strategies[:2]
    return ExperimentConfig.from_dict(data)
