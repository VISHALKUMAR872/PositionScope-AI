"""Unit tests for token-aware evidence placement and actual position measurement."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.context import place_evidence_at_position
from positionscope.schemas import ChunkRecord


def _make_chunk(cid: str, words: int = 40) -> ChunkRecord:
    text = f"Passage {cid} " + " ".join(f"token{i}" for i in range(words))
    return ChunkRecord(
        chunk_id=cid,
        source_document_id="doc_1",
        source_filename="doc.txt",
        page_number=1,
        chunk_index=0,
        text=text,
        character_count=len(text),
        token_count=words + 2,
    )


class TestPositioner(unittest.TestCase):
    def test_places_evidence_near_requested_bins_and_measures_actual(self) -> None:
        ev = [_make_chunk("ev_0", words=40)]
        distractors = [_make_chunk(f"d_{i}", words=40) for i in range(9)]

        positions = {}
        for bin_pct in (0, 25, 50, 75, 100):
            rendered = place_evidence_at_position(ev, distractors, requested_position=bin_pct)
            self.assertEqual(rendered.requested_position, bin_pct)
            self.assertIsNotNone(rendered.actual_position)
            assert rendered.actual_position is not None
            positions[bin_pct] = rendered.actual_position

            # Exact same evidence and distractor set must be preserved
            ordered_ids = [c.chunk_id for c in rendered.ordered_chunks]
            self.assertEqual(len(ordered_ids), 10)
            self.assertIn("ev_0", ordered_ids)
            self.assertEqual(set(ordered_ids), {"ev_0"} | {d.chunk_id for d in distractors})

            # Distractor relative order must remain identical across position bins
            dist_only = [cid for cid in ordered_ids if cid != "ev_0"]
            self.assertEqual(dist_only, [d.chunk_id for d in distractors])

        # Actual measured positions must increase monotonically from 0% to 100%
        self.assertLess(positions[0], positions[25])
        self.assertLess(positions[25], positions[50])
        self.assertLess(positions[50], positions[75])
        self.assertLess(positions[75], positions[100])
        # Middle placement should be close to 0.50
        self.assertAlmostEqual(positions[50], 0.5, delta=0.1)

    def test_token_aware_placement_with_unequal_chunk_lengths(self) -> None:
        # Very long first distractor + short remaining distractors
        ev = [_make_chunk("ev_0", words=20)]
        distractors = [_make_chunk("d_long", words=200)] + [
            _make_chunk(f"d_{i}", words=20) for i in range(1, 9)
        ]
        rendered = place_evidence_at_position(ev, distractors, requested_position=50)
        assert rendered.actual_position is not None
        # Token-aware placement should put ev_0 right after d_long (~50% token mark), not at index 4
        ev_idx = [c.chunk_id for c in rendered.ordered_chunks].index("ev_0")
        self.assertLessEqual(ev_idx, 2)
        self.assertAlmostEqual(rendered.actual_position, 0.5, delta=0.12)

    def test_rejects_invalid_positions(self) -> None:
        ev = [_make_chunk("ev_0")]
        with self.assertRaises(ValueError):
            place_evidence_at_position(ev, [], requested_position=-5)
        with self.assertRaises(ValueError):
            place_evidence_at_position(ev, [], requested_position=105)
        with self.assertRaises(ValueError):
            place_evidence_at_position([], [_make_chunk("d_0")], requested_position=50)


if __name__ == "__main__":
    unittest.main()
