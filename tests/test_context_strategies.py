"""Unit tests for all context construction strategies."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.context import build_context_for_strategy
from positionscope.schemas import ChunkRecord


def _chunk(cid: str) -> ChunkRecord:
    text = f"Content for {cid} with enough words to count tokens accurately."
    return ChunkRecord(
        chunk_id=cid,
        source_document_id="doc",
        source_filename="doc.txt",
        chunk_index=0,
        text=text,
        character_count=len(text),
        token_count=10,
    )


class TestContextStrategies(unittest.TestCase):
    def setUp(self) -> None:
        self.ev1 = _chunk("ev_1")
        self.ev2 = _chunk("ev_2")
        self.dists = [_chunk(f"d_{i}") for i in range(4)]

    def test_oracle_relevance_first_places_evidence_at_start(self) -> None:
        res = build_context_for_strategy(
            strategy="oracle_relevance_first",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1],
            distractor_chunks=self.dists,
        )
        self.assertEqual(res.strategy_name, "oracle_relevance_first")
        self.assertEqual(res.rendered.ordered_chunks[0].chunk_id, "ev_1")

    def test_balanced_edge_multi_evidence_places_at_both_ends(self) -> None:
        res = build_context_for_strategy(
            strategy="balanced_edge",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1, self.ev2],
            distractor_chunks=self.dists,
        )
        ids = [c.chunk_id for c in res.rendered.ordered_chunks]
        self.assertEqual(ids[0], "ev_1")
        self.assertEqual(ids[-1], "ev_2")
        self.assertEqual(len(ids), 6)

    def test_balanced_edge_single_evidence_respects_edge_side(self) -> None:
        res_start = build_context_for_strategy(
            strategy="balanced_edge",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1],
            distractor_chunks=self.dists,
            requested_position=0,
        )
        res_end = build_context_for_strategy(
            strategy="balanced_edge",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1],
            distractor_chunks=self.dists,
            requested_position=100,
        )
        self.assertEqual(res_start.rendered.ordered_chunks[0].chunk_id, "ev_1")
        self.assertEqual(res_end.rendered.ordered_chunks[-1].chunk_id, "ev_1")

    def test_random_order_is_deterministic_for_seed(self) -> None:
        r1 = build_context_for_strategy(
            strategy="random_order",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1],
            distractor_chunks=self.dists,
            seed=42,
        )
        r2 = build_context_for_strategy(
            strategy="random_order",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1],
            distractor_chunks=self.dists,
            seed=42,
        )
        self.assertEqual(
            [c.chunk_id for c in r1.rendered.ordered_chunks],
            [c.chunk_id for c in r2.rendered.ordered_chunks],
        )

    def test_hierarchical_marked_as_separate_pipeline(self) -> None:
        res = build_context_for_strategy(
            strategy="hierarchical",
            evaluation_mode="controlled_oracle",
            evidence_chunks=[self.ev1],
            distractor_chunks=self.dists,
            requested_position=50,
        )
        self.assertEqual(res.pipeline_type, "hierarchical")


if __name__ == "__main__":
    unittest.main()
