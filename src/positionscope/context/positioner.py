"""Token-aware evidence placement and actual normalized position measurement."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from positionscope.context.token_counter import TokenCounter
from positionscope.schemas import ChunkRecord

CHUNK_SEPARATOR = "\n\n"


@dataclass
class RenderedContext:
    """Result of assembling and measuring an ordered list of chunks."""

    ordered_chunks: List[ChunkRecord]
    context_text: str
    total_context_tokens: int
    requested_position: int | None
    actual_position: float | None  # in [0.0, 1.0]
    evidence_token_spans: List[Tuple[int, int]]
    tokenization_method: str
    evidence_positions: List[float] = field(default_factory=list)
    evidence_span: float | None = None


def format_chunk_block(chunk: ChunkRecord) -> str:
    """Format a chunk with its source chunk_id header (never includes gold labels)."""
    page_part = f" | Page: {chunk.page_number}" if chunk.page_number is not None else ""
    return f"[Chunk ID: {chunk.chunk_id} | Source: {chunk.source_filename}{page_part}]\n{chunk.text}"


def render_and_measure_context(
    ordered_chunks: Sequence[ChunkRecord],
    evidence_ids: Sequence[str],
    *,
    requested_position: int | None = None,
    token_counter: TokenCounter | None = None,
) -> RenderedContext:
    """Render chunks into a context string and measure exact token-relative evidence position.

    Position definition (Section 4.2 of PROJECT.md):
        normalized_position = target_evidence_midpoint_token / total_context_tokens
    measured strictly over the assembled document context (excluding system instructions
    and user question).
    """
    counter = token_counter or TokenCounter()
    ev_set = set(evidence_ids)
    blocks = [format_chunk_block(c) for c in ordered_chunks]
    context_text = CHUNK_SEPARATOR.join(blocks)

    sep_tokens = counter.count(CHUNK_SEPARATOR)
    cursor = 0
    evidence_spans: List[Tuple[int, int]] = []

    for idx, (chunk, block) in enumerate(zip(ordered_chunks, blocks)):
        if idx > 0:
            cursor += sep_tokens
        block_tokens = counter.count(block)
        start_tok = cursor
        end_tok = cursor + block_tokens
        if chunk.chunk_id in ev_set:
            evidence_spans.append((start_tok, end_tok))
        cursor = end_tok

    total_tokens = cursor
    actual_position: float | None = None
    evidence_positions: List[float] = []
    evidence_span: float | None = None
    if evidence_spans and total_tokens > 0:
        # Per-evidence normalized midpoints + mean midpoint + span (max - min)
        midpoints = [(s + e) / 2.0 for s, e in evidence_spans]
        evidence_positions = [round(m / float(total_tokens), 6) for m in midpoints]
        mean_mid = sum(midpoints) / len(midpoints)
        actual_position = round(mean_mid / float(total_tokens), 6)
        evidence_span = round(max(evidence_positions) - min(evidence_positions), 6)

    return RenderedContext(
        ordered_chunks=list(ordered_chunks),
        context_text=context_text,
        total_context_tokens=total_tokens,
        requested_position=requested_position,
        actual_position=actual_position,
        evidence_token_spans=evidence_spans,
        tokenization_method=counter.method_name,
        evidence_positions=evidence_positions,
        evidence_span=evidence_span,
    )


def place_evidence_at_position(
    evidence_chunks: Sequence[ChunkRecord],
    distractor_chunks: Sequence[ChunkRecord],
    requested_position: int,
    *,
    token_counter: TokenCounter | None = None,
) -> RenderedContext:
    """Place evidence chunk(s) so their token midpoint is as close as possible to requested_position.

    Args:
        evidence_chunks: Required gold evidence chunk(s) to embed.
        distractor_chunks: Fixed ordered distractor chunks (preserved in order across positions).
        requested_position: Target percentage in [0, 100] (e.g., 0, 25, 50, 75, 100).
        token_counter: Optional TokenCounter instance.

    Returns:
        RenderedContext containing the chosen ordering and actual measured token position.
    """
    if not evidence_chunks:
        raise ValueError("At least one evidence chunk is required for controlled placement.")
    if requested_position < 0 or requested_position > 100:
        raise ValueError("requested_position must be between 0 and 100.")

    counter = token_counter or TokenCounter()
    ev_list = list(evidence_chunks)
    dist_list = list(distractor_chunks)
    ev_ids = [c.chunk_id for c in ev_list]

    if not dist_list:
        return render_and_measure_context(
            ev_list,
            ev_ids,
            requested_position=requested_position,
            token_counter=counter,
        )

    # Fast exact O(N) token-aware slot search over all insertion points 0..len(dist_list)
    sep_tokens = counter.count(CHUNK_SEPARATOR)
    ev_blocks_tokens = sum(counter.count(format_chunk_block(c)) for c in ev_list) + sep_tokens * (
        len(ev_list) - 1
    )
    dist_tokens = [counter.count(format_chunk_block(c)) for c in dist_list]

    prefix = [0]
    for tok in dist_tokens:
        prefix.append(prefix[-1] + tok)

    total_chunks = len(ev_list) + len(dist_list)
    total_tokens = ev_blocks_tokens + prefix[-1] + sep_tokens * (total_chunks - 1)
    target_frac = requested_position / 100.0

    best_slot = 0
    best_error = float("inf")
    for slot in range(len(dist_list) + 1):
        # Tokens before evidence block when inserted at index `slot`
        tokens_before = prefix[slot] + (sep_tokens * slot if slot > 0 else 0)
        ev_midpoint = tokens_before + (ev_blocks_tokens / 2.0)
        frac = ev_midpoint / float(total_tokens) if total_tokens > 0 else 0.0
        err = abs(frac - target_frac)
        if err < best_error:
            best_error = err
            best_slot = slot

    # Explicit boundary guarantees for 0% (beginning) and 100% (end)
    if requested_position == 0:
        best_slot = 0
    elif requested_position == 100:
        best_slot = len(dist_list)

    ordered = dist_list[:best_slot] + ev_list + dist_list[best_slot:]
    return render_and_measure_context(
        ordered,
        ev_ids,
        requested_position=requested_position,
        token_counter=counter,
    )
