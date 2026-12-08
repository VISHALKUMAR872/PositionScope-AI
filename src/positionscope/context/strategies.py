"""Context construction strategies behind a common interface."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

from positionscope.context.positioner import (
    RenderedContext,
    place_evidence_at_position,
    render_and_measure_context,
)
from positionscope.context.token_counter import TokenCounter
from positionscope.schemas import ChunkRecord


@dataclass
class StrategyResult:
    strategy_name: str
    pipeline_type: str  # single_pass | hierarchical
    rendered: RenderedContext
    description: str


def build_context_for_strategy(
    *,
    strategy: str,
    evaluation_mode: str,
    evidence_chunks: Sequence[ChunkRecord],
    distractor_chunks: Sequence[ChunkRecord],
    retrieved_chunks: Optional[Sequence[ChunkRecord]] = None,
    requested_position: Optional[int] = None,
    seed: int = 42,
    edge_single_evidence_side: str = "beginning",
    token_counter: Optional[TokenCounter] = None,
) -> StrategyResult:
    """Construct an ordered context according to the requested strategy and mode.

    In `controlled_oracle` mode, the exact same `evidence_chunks` and `distractor_chunks`
    are used across all position bins and strategies.
    In `end_to_end_rag` mode, `retrieved_chunks` (ordered by descending retrieval score)
    are arranged without using gold annotations.
    """
    counter = token_counter or TokenCounter()
    ev_ids = [c.chunk_id for c in evidence_chunks]

    if evaluation_mode == "controlled_oracle":
        return _build_controlled(
            strategy=strategy,
            evidence_chunks=list(evidence_chunks),
            distractor_chunks=list(distractor_chunks),
            ev_ids=ev_ids,
            requested_position=requested_position,
            seed=seed,
            edge_single_evidence_side=edge_single_evidence_side,
            counter=counter,
        )
    if evaluation_mode == "end_to_end_rag":
        if retrieved_chunks is None:
            raise ValueError("retrieved_chunks must be supplied in end_to_end_rag mode.")
        return _build_rag(
            strategy=strategy,
            retrieved_chunks=list(retrieved_chunks),
            ev_ids=ev_ids,
            seed=seed,
            edge_single_evidence_side=edge_single_evidence_side,
            counter=counter,
        )
    raise ValueError(f"Unsupported evaluation_mode: {evaluation_mode}")


def _build_controlled(
    *,
    strategy: str,
    evidence_chunks: List[ChunkRecord],
    distractor_chunks: List[ChunkRecord],
    ev_ids: List[str],
    requested_position: Optional[int],
    seed: int,
    edge_single_evidence_side: str,
    counter: TokenCounter,
) -> StrategyResult:
    pos = 50 if requested_position is None else requested_position

    if strategy == "baseline_order":
        rendered = place_evidence_at_position(
            evidence_chunks,
            distractor_chunks,
            requested_position=pos,
            token_counter=counter,
        )
        return StrategyResult(
            strategy_name="baseline_order",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Controlled baseline placing gold evidence at the requested position bin.",
        )

    if strategy in ("oracle_relevance_first", "relevance_first"):
        ordered = evidence_chunks + distractor_chunks
        rendered = render_and_measure_context(
            ordered,
            ev_ids,
            requested_position=0,
            token_counter=counter,
        )
        return StrategyResult(
            strategy_name="oracle_relevance_first",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Oracle relevance-first ordering (diagnostic only; gold evidence placed first).",
        )

    if strategy == "balanced_edge":
        if len(evidence_chunks) >= 2:
            # Place primary evidence at beginning, secondary evidence at end, distractors between.
            first_ev = [evidence_chunks[0]]
            last_ev = [evidence_chunks[1]]
            middle = evidence_chunks[2:] + distractor_chunks
            ordered = first_ev + middle + last_ev
            rendered = render_and_measure_context(
                ordered,
                ev_ids,
                requested_position=requested_position,
                token_counter=counter,
            )
        else:
            # Single-evidence case: respect requested edge (0 or 100) or configured edge side
            if requested_position == 100 or (
                requested_position is None and edge_single_evidence_side == "end"
            ):
                ordered = distractor_chunks + evidence_chunks
                req_pos = 100
            else:
                ordered = evidence_chunks + distractor_chunks
                req_pos = 0
            rendered = render_and_measure_context(
                ordered,
                ev_ids,
                requested_position=req_pos,
                token_counter=counter,
            )
        return StrategyResult(
            strategy_name="balanced_edge",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Balanced edge placement keeping strongest evidence at context boundaries.",
        )

    if strategy == "random_order":
        combined = evidence_chunks + distractor_chunks
        rng = random.Random(seed)
        rng.shuffle(combined)
        rendered = render_and_measure_context(
            combined,
            ev_ids,
            requested_position=requested_position,
            token_counter=counter,
        )
        return StrategyResult(
            strategy_name="random_order",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Deterministic random-order control permutation.",
        )

    if strategy == "hierarchical":
        # Start from the baseline position ordering before hierarchical group extraction
        rendered = place_evidence_at_position(
            evidence_chunks,
            distractor_chunks,
            requested_position=pos,
            token_counter=counter,
        )
        return StrategyResult(
            strategy_name="hierarchical",
            pipeline_type="hierarchical",
            rendered=rendered,
            description="Multi-stage hierarchical evidence extraction and synthesis pipeline.",
        )

    if strategy == "closed_book":
        rendered = RenderedContext(
            ordered_chunks=[],
            context_text="",
            total_context_tokens=0,
            requested_position=None,
            actual_position=None,
            evidence_token_spans=[],
            tokenization_method=counter.method_name,
            evidence_positions=[],
            evidence_span=None,
        )
        return StrategyResult(
            strategy_name="closed_book",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Closed-book 0-context parametric knowledge floor.",
        )

    if strategy == "gold_only":
        rendered = render_and_measure_context(
            evidence_chunks,
            ev_ids,
            requested_position=0,
            token_counter=counter,
        )
        return StrategyResult(
            strategy_name="gold_only",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Gold-only oracle ceiling containing only supporting evidence chunks with zero distractors.",
        )

    raise ValueError(f"Unsupported strategy: {strategy}")


def _build_rag(
    *,
    strategy: str,
    retrieved_chunks: List[ChunkRecord],
    ev_ids: List[str],
    seed: int,
    edge_single_evidence_side: str,
    counter: TokenCounter,
) -> StrategyResult:
    if strategy in ("baseline_order", "relevance_first", "oracle_relevance_first"):
        # Retrieval-ranked order (descending BM25 score)
        ordered = list(retrieved_chunks)
        name = "baseline_order" if strategy == "baseline_order" else "relevance_first"
        rendered = render_and_measure_context(
            ordered, ev_ids, requested_position=None, token_counter=counter
        )
        return StrategyResult(
            strategy_name=name,
            pipeline_type="single_pass",
            rendered=rendered,
            description="Retrieval-ranked order (highest retrieval score first).",
        )

    if strategy == "balanced_edge":
        # Place rank-1 at start, rank-2 at end, rank-3 at index 1, rank-4 at index -2, etc.
        n = len(retrieved_chunks)
        ordered = [None] * n  # type: ignore[list-item]
        left = 0
        right = n - 1
        place_left = edge_single_evidence_side != "end"
        for chunk in retrieved_chunks:
            if place_left:
                ordered[left] = chunk  # type: ignore[call-overload]
                left += 1
            else:
                ordered[right] = chunk  # type: ignore[call-overload]
                right -= 1
            place_left = not place_left
        rendered = render_and_measure_context(
            ordered, ev_ids, requested_position=None, token_counter=counter
        )
        return StrategyResult(
            strategy_name="balanced_edge",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Balanced edge placement interleaving top retrieved chunks at both ends.",
        )

    if strategy == "random_order":
        ordered = list(retrieved_chunks)
        rng = random.Random(seed)
        rng.shuffle(ordered)
        rendered = render_and_measure_context(
            ordered, ev_ids, requested_position=None, token_counter=counter
        )
        return StrategyResult(
            strategy_name="random_order",
            pipeline_type="single_pass",
            rendered=rendered,
            description="Deterministic random-order permutation of retrieved passages.",
        )

    if strategy == "hierarchical":
        ordered = list(retrieved_chunks)
        rendered = render_and_measure_context(
            ordered, ev_ids, requested_position=None, token_counter=counter
        )
        return StrategyResult(
            strategy_name="hierarchical",
            pipeline_type="hierarchical",
            rendered=rendered,
            description="Hierarchical group-extraction pipeline over retrieved passages.",
        )

    raise ValueError(f"Unsupported strategy: {strategy}")
