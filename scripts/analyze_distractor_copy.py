"""Deterministic Distractor-Copy Behavioral Mechanism Analysis (Zero GPU Calls).

Reads stored `test_case_results` (including full `rendered_context`) directly from
PositionScope AI's SQLite database and classifies every wrong, non-abstained prediction
into mutually exclusive source categories:
  - distractor_copy: normalized answer appears in a hard-negative distractor chunk only
  - gold_wrong_span: normalized answer appears in a gold evidence chunk only
  - both_gold_and_distractor: appears in both gold and distractor chunks
  - neutral_filler_copy: appears only in a synthetic neutral-filler chunk
  - parametric_or_ungrounded: appears in no context chunk (parametric guess / hallucination)

Usage:
    PYTHONPATH=src python scripts/analyze_distractor_copy.py \
      --db storage/positionscope.db \
      --run-ids run_884a10f840ef run_1e3678900320 run_2b5a87f5c8cb run_a5c6806f7833 \
                run_f62beaaf7797 run_41ad214a48a8 run_acce08cf9ec5 run_0ae03537774a \
      --out-json data/empirical_results/v22_distractor_copy.json
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from positionscope.evaluation import normalize_answer

_CHUNK_SPLIT_RE = re.compile(r"\[Chunk ID:\s*([^\]|]+?)(?:\s*\|[^\]]*)?\]\s*")
_TRIVIAL_TOKENS = frozenset({"yes", "no", "true", "false", "a", "an", "the", "in", "on", "of", "to"})
_ABSTENTION_PATTERNS = (
    "do not have enough information",
    "don't have enough information",
    "not enough information",
    "insufficient information",
    "cannot be determined",
    "can't be determined",
    "not provided in the context",
    "not mentioned",
    "cannot answer",
    "unable to answer",
    "unknown",
    "n/a",
)


def parse_rendered_chunks(rendered_context: str) -> List[Tuple[str, str]]:
    """Parse `[Chunk ID: ...]` blocks from a rendered context string into (chunk_id, body)."""
    if not rendered_context:
        return []
    matches = list(_CHUNK_SPLIT_RE.finditer(rendered_context))
    if not matches:
        return []
    blocks: List[Tuple[str, str]] = []
    for idx, m in enumerate(matches):
        cid = m.group(1).strip()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(rendered_context)
        blocks.append((cid, rendered_context[start:end].strip()))
    return blocks


def _contains_normalized_span(norm_pred: str, norm_text: str) -> bool:
    if not norm_pred or not norm_text:
        return False
    # Token-boundary match on whitespace-normalized strings
    padded_text = f" {norm_text} "
    padded_pred = f" {norm_pred} "
    return padded_pred in padded_text


def classify_wrong_answer_source(
    predicted_answer: str,
    rendered_context: str,
    gold_evidence_ids: List[str],
    *,
    abstained: bool = False,
    answer_exact_match: float = 0.0,
    parse_status: str = "ok",
) -> str:
    """Classify an observation's behavioral mechanism."""
    if parse_status == "parse_error":
        return "parse_error"
    if answer_exact_match >= 1.0:
        return "correct"

    pred_lower = (predicted_answer or "").strip().lower()
    if abstained or not pred_lower or any(p in pred_lower for p in _ABSTENTION_PATTERNS):
        return "abstain"

    norm_pred = normalize_answer(predicted_answer)
    if not norm_pred or norm_pred in _TRIVIAL_TOKENS or len(norm_pred) < 2:
        return "binary_or_trivial_wrong"

    gold_set = {str(g).strip() for g in gold_evidence_ids}
    chunks = parse_rendered_chunks(rendered_context)
    if not chunks:
        return "no_rendered_context"

    in_gold = False
    in_hard_neg = False
    in_neutral = False

    for cid, body in chunks:
        norm_body = normalize_answer(body)
        if not _contains_normalized_span(norm_pred, norm_body):
            continue
        if cid in gold_set:
            in_gold = True
        elif cid.startswith("neutral_filler") or cid.startswith("filler_") or "archival" in cid.lower():
            in_neutral = True
        else:
            in_hard_neg = True

    if in_hard_neg and not in_gold:
        return "distractor_copy"
    if in_gold and not in_hard_neg:
        return "gold_wrong_span"
    if in_gold and in_hard_neg:
        return "both_gold_and_distractor"
    if in_neutral:
        return "neutral_filler_copy"
    return "parametric_or_ungrounded"


def summarize_copy_bucket(labels: List[str]) -> Dict[str, Any]:
    n = len(labels)
    counts: Dict[str, int] = defaultdict(int)
    for lbl in labels:
        counts[lbl] += 1

    wrong_non_trivial = (
        counts["distractor_copy"]
        + counts["gold_wrong_span"]
        + counts["both_gold_and_distractor"]
        + counts["neutral_filler_copy"]
        + counts["parametric_or_ungrounded"]
    )
    denom = max(wrong_non_trivial, 1)
    return {
        "n_total": n,
        "n_wrong_substantive": wrong_non_trivial,
        "correct_count": counts["correct"],
        "abstain_count": counts["abstain"],
        "binary_or_trivial_wrong_count": counts["binary_or_trivial_wrong"],
        "distractor_copy_count": counts["distractor_copy"],
        "gold_wrong_span_count": counts["gold_wrong_span"],
        "both_gold_and_distractor_count": counts["both_gold_and_distractor"],
        "neutral_filler_copy_count": counts["neutral_filler_copy"],
        "parametric_or_ungrounded_count": counts["parametric_or_ungrounded"],
        "distractor_copy_rate_of_wrong": round(counts["distractor_copy"] / denom, 6) if wrong_non_trivial else None,
        "gold_wrong_span_rate_of_wrong": round(counts["gold_wrong_span"] / denom, 6) if wrong_non_trivial else None,
        "parametric_rate_of_wrong": round(counts["parametric_or_ungrounded"] / denom, 6) if wrong_non_trivial else None,
        "neutral_copy_rate_of_wrong": round(counts["neutral_filler_copy"] / denom, 6) if wrong_non_trivial else None,
    }


def analyze_run_from_db(conn: sqlite3.Connection, run_id: str) -> Dict[str, Any]:
    conn.row_factory = sqlite3.Row
    run_row = conn.execute(
        "SELECT run_id, model, experiment_name, prompt_hash FROM experiment_runs WHERE run_id = ?",
        (run_id,),
    ).fetchone()
    rows = conn.execute(
        """
        SELECT case_id, context_length_chunks, requested_position, predicted_answer,
               gold_evidence_ids_json, abstained, answer_exact_match, parse_status, rendered_context
        FROM test_case_results
        WHERE run_id = ? AND status = 'completed'
        """,
        (run_id,),
    ).fetchall()

    all_labels: List[str] = []
    by_len: Dict[int, List[str]] = defaultdict(list)
    by_len_pos: Dict[Tuple[int, Optional[int]], List[str]] = defaultdict(list)

    for r in rows:
        gold_ids = json.loads(r["gold_evidence_ids_json"] or "[]")
        lbl = classify_wrong_answer_source(
            predicted_answer=r["predicted_answer"] or "",
            rendered_context=r["rendered_context"] or "",
            gold_evidence_ids=gold_ids,
            abstained=bool(r["abstained"]),
            answer_exact_match=float(r["answer_exact_match"] or 0.0),
            parse_status=str(r["parse_status"] or "ok"),
        )
        all_labels.append(lbl)
        cl = int(r["context_length_chunks"])
        pos = int(r["requested_position"]) if r["requested_position"] is not None else None
        by_len[cl].append(lbl)
        by_len_pos[(cl, pos)].append(lbl)

    return {
        "run_id": run_id,
        "model": run_row["model"] if run_row else "unknown",
        "experiment_name": run_row["experiment_name"] if run_row else "",
        "prompt_hash": run_row["prompt_hash"] if run_row else "",
        "overall": summarize_copy_bucket(all_labels),
        "by_length": {str(k): summarize_copy_bucket(v) for k, v in sorted(by_len.items())},
        "by_length_and_position": {
            f"len={k[0]}|pos={k[1]}": summarize_copy_bucket(v)
            for k, v in sorted(by_len_pos.items(), key=lambda x: (x[0][0], -1 if x[0][1] is None else x[0][1]))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Distractor-copy behavioral analysis from SQLite DB")
    parser.add_argument("--db", type=str, default="storage/positionscope.db")
    parser.add_argument("--run-ids", nargs="+", required=True)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    conn = sqlite3.connect(args.db)
    results: Dict[str, Any] = {}
    try:
        for rid in args.run_ids:
            res = analyze_run_from_db(conn, rid)
            results[rid] = res
            print(f"\n=== {rid} ({res['model']}) [{res['experiment_name']}] ===")
            for cl, st in res["by_length"].items():
                dc = f"{st['distractor_copy_rate_of_wrong']:.3f}" if st["distractor_copy_rate_of_wrong"] is not None else "N/A"
                gw = f"{st['gold_wrong_span_rate_of_wrong']:.3f}" if st["gold_wrong_span_rate_of_wrong"] is not None else "N/A"
                pm = f"{st['parametric_rate_of_wrong']:.3f}" if st["parametric_rate_of_wrong"] is not None else "N/A"
                nc = f"{st['neutral_copy_rate_of_wrong']:.3f}" if st["neutral_copy_rate_of_wrong"] is not None else "N/A"
                print(
                    f"  len={cl:>2s} (n_wrong={st['n_wrong_substantive']:4d}) | "
                    f"DistractorCopy={dc} | GoldWrongSpan={gw} | Parametric={pm} | NeutralCopy={nc}"
                )
    finally:
        conn.close()

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved distractor-copy analysis to {out_path}")


if __name__ == "__main__":
    main()
