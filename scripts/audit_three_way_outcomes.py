"""Retrospective three-way outcome audit (correct / wrong / abstain / parse_error),
conditional accuracy given answered, rendered-prompt integrity check, and optional
forced-answer conversion analysis.

Zero GPU calls required for stored runs in data/empirical_results/.

Usage:
    PYTHONPATH=src python scripts/audit_three_way_outcomes.py \
      --dir data/empirical_results \
      --run-ids run_884a10f840ef run_1e3678900320 run_2b5a87f5c8cb run_a5c6806f7833 run_f62beaaf7797 run_41ad214a48a8 \
      --out-json data/empirical_results/v21_three_way_audit.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ABSTENTION_PATTERNS = (
    "do not have enough information",
    "don't have enough information",
    "not enough information",
    "insufficient information",
    "cannot be determined",
    "can't be determined",
    "not provided in the context",
    "not mentioned in the context",
    "not mentioned",
    "cannot answer",
    "unable to answer",
    "no information",
)
_EXACT_ABSTENTION_TOKENS = frozenset({"unknown", "n/a", "none", "null"})

_CHUNK_HEADER_RE = re.compile(r"\[Chunk ID:\s*([^\|\]]+)")


def classify_outcome(row: Dict[str, Any]) -> str:
    """Classify a completed observation into one of: correct | wrong | abstain | parse_error."""
    parse_status = str(row.get("parse_status") or "ok").strip().lower()
    if parse_status == "parse_error":
        return "parse_error"

    em_raw = row.get("answer_exact_match", 0.0)
    try:
        em = float(em_raw) if em_raw not in (None, "") else 0.0
    except (TypeError, ValueError):
        em = 0.0
    if em >= 1.0:
        return "correct"

    abstained_raw = row.get("abstained", False)
    if isinstance(abstained_raw, str):
        abstained_flag = abstained_raw.strip().lower() in ("true", "1", "yes")
    else:
        abstained_flag = bool(abstained_raw)

    pred = str(row.get("predicted_answer") or "").strip().lower()
    if abstained_flag or not pred or pred in _EXACT_ABSTENTION_TOKENS or any(pat in pred for pat in _ABSTENTION_PATTERNS):
        return "abstain"

    return "wrong"


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _to_int_or_none(val: Any) -> Optional[int]:
    if val in (None, ""):
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def load_run_rows(path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Load a run JSON or CSV file and return (metadata, completed_rows)."""
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "results" in payload:
            meta = payload.get("run", {}) if isinstance(payload.get("run"), dict) else {}
            rows = [r for r in payload["results"] if str(r.get("status", "completed")) == "completed"]
            return meta, rows
        if isinstance(payload, list):
            rows = [r for r in payload if str(r.get("status", "completed")) == "completed"]
            return {}, rows
        raise ValueError(f"Unrecognized JSON schema in {path}")

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [dict(r) for r in reader if str(r.get("status", "completed")) == "completed"]
    return {}, rows


def _summarize_bucket(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "correct_rate": 0.0,
            "wrong_rate": 0.0,
            "abstain_rate": 0.0,
            "parse_error_rate": 0.0,
            "n_answered": 0,
            "em_given_answered": None,
            "f1_given_answered": None,
            "mean_em": 0.0,
            "mean_f1": 0.0,
        }

    counts = {"correct": 0, "wrong": 0, "abstain": 0, "parse_error": 0}
    answered_em: List[float] = []
    answered_f1: List[float] = []
    all_em: List[float] = []
    all_f1: List[float] = []

    for row in rows:
        label = classify_outcome(row)
        counts[label] += 1
        em = _to_float(row.get("answer_exact_match", 0.0))
        f1 = _to_float(row.get("answer_f1", 0.0))
        all_em.append(em)
        all_f1.append(f1)
        if label in ("correct", "wrong"):
            answered_em.append(em)
            answered_f1.append(f1)

    n_ans = len(answered_em)
    return {
        "n": n,
        "correct_count": counts["correct"],
        "wrong_count": counts["wrong"],
        "abstain_count": counts["abstain"],
        "parse_error_count": counts["parse_error"],
        "correct_rate": round(counts["correct"] / n, 6),
        "wrong_rate": round(counts["wrong"] / n, 6),
        "abstain_rate": round(counts["abstain"] / n, 6),
        "parse_error_rate": round(counts["parse_error"] / n, 6),
        "n_answered": n_ans,
        "em_given_answered": round(sum(answered_em) / n_ans, 6) if n_ans else None,
        "f1_given_answered": round(sum(answered_f1) / n_ans, 6) if n_ans else None,
        "mean_em": round(sum(all_em) / n, 6),
        "mean_f1": round(sum(all_f1) / n, 6),
    }


def audit_rendered_prompts(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify rendered_context presence, chunk header counts, and SHA-256 manifest."""
    present = 0
    header_mismatches = 0
    hasher = hashlib.sha256()

    ordered = sorted(
        rows,
        key=lambda r: (
            str(r.get("case_id", "")),
            str(r.get("strategy", "")),
            _to_int_or_none(r.get("context_length_chunks")) or 0,
            _to_int_or_none(r.get("requested_position")) if r.get("requested_position") not in (None, "") else -1,
        ),
    )
    for row in ordered:
        ctx = row.get("rendered_context")
        if isinstance(ctx, str) and ctx.strip():
            present += 1
            headers = _CHUNK_HEADER_RE.findall(ctx)
            expected_len = _to_int_or_none(row.get("context_length_chunks"))
            if expected_len is not None and expected_len > 0 and len(headers) != expected_len:
                header_mismatches += 1
            key = (
                f"{row.get('case_id')}|{row.get('strategy')}|"
                f"{row.get('context_length_chunks')}|{row.get('requested_position')}\n"
            )
            hasher.update(key.encode("utf-8"))
            hasher.update(ctx.encode("utf-8"))
            hasher.update(b"\n---\n")

    return {
        "n_rows": len(rows),
        "rendered_context_present": present,
        "rendered_context_missing": len(rows) - present,
        "chunk_header_mismatches": header_mismatches,
        "manifest_sha256": hasher.hexdigest() if present else None,
    }


def audit_run(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Produce a full three-way outcome audit grouped by (length, bin) and category."""
    by_len_bin: Dict[Tuple[int, Optional[int]], List[Dict[str, Any]]] = defaultdict(list)
    by_len: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for row in rows:
        ctx_len = _to_int_or_none(row.get("context_length_chunks")) or 0
        req_pos = _to_int_or_none(row.get("requested_position"))
        cat = str(row.get("question_category") or "unknown")
        by_len[ctx_len].append(row)
        by_len_bin[(ctx_len, req_pos)].append(row)
        by_cat[cat].append(row)

    length_summary = {
        str(k): _summarize_bucket(v) for k, v in sorted(by_len.items())
    }
    length_bin_summary = {
        f"len={k[0]}|pos={k[1]}": _summarize_bucket(v)
        for k, v in sorted(by_len_bin.items(), key=lambda x: (x[0][0], -1 if x[0][1] is None else x[0][1]))
    }
    category_summary = {
        k: _summarize_bucket(v) for k, v in sorted(by_cat.items())
    }

    return {
        "label": label,
        "overall": _summarize_bucket(rows),
        "by_length": length_summary,
        "by_length_and_position": length_bin_summary,
        "by_category": category_summary,
        "rendered_prompt_audit": audit_rendered_prompts(rows),
    }


def compare_forced_answer_conversion(
    baseline_rows: List[Dict[str, Any]],
    forced_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Pair baseline vs. forced-answer calls on (case_id, length, pos) to measure abstention recovery."""
    def _key(r: Dict[str, Any]) -> Tuple[str, int, Optional[int]]:
        return (
            str(r.get("case_id", "")),
            _to_int_or_none(r.get("context_length_chunks")) or 0,
            _to_int_or_none(r.get("requested_position")),
        )

    b_map = {_key(r): r for r in baseline_rows}
    f_map = {_key(r): r for r in forced_rows}
    shared = sorted(set(b_map.keys()) & set(f_map.keys()), key=lambda x: (x[0], x[1], -1 if x[2] is None else x[2]))

    transitions: Dict[str, int] = defaultdict(int)
    abstain_total = 0
    abstain_to_correct = 0
    abstain_to_wrong = 0
    abstain_still_abstain = 0

    for k in shared:
        b_out = classify_outcome(b_map[k])
        f_out = classify_outcome(f_map[k])
        transitions[f"{b_out}->{f_out}"] += 1
        if b_out == "abstain":
            abstain_total += 1
            if f_out == "correct":
                abstain_to_correct += 1
            elif f_out == "wrong":
                abstain_to_wrong += 1
            elif f_out == "abstain":
                abstain_still_abstain += 1

    return {
        "n_paired_observations": len(shared),
        "baseline_abstentions": abstain_total,
        "abstention_recovery_rate": round(abstain_to_correct / abstain_total, 6) if abstain_total else None,
        "abstention_to_wrong_rate": round(abstain_to_wrong / abstain_total, 6) if abstain_total else None,
        "abstention_persisted_rate": round(abstain_still_abstain / abstain_total, 6) if abstain_total else None,
        "transitions": dict(sorted(transitions.items())),
    }


def _resolve_run_file(data_dir: Path, run_id: str) -> Path:
    for ext in (".json", ".csv"):
        matches = sorted(data_dir.glob(f"{run_id}*{ext}"))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find {run_id}*.json or .csv in {data_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-way outcome audit (correct/wrong/abstain) on stored runs")
    parser.add_argument("--dir", type=str, default="data/empirical_results")
    parser.add_argument("--run-ids", nargs="+", required=True, help="Run ID prefixes (e.g., run_f62beaaf7797)")
    parser.add_argument("--forced-pair", nargs=2, metavar=("BASE_RUN_ID", "FORCED_RUN_ID"), default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.dir)
    audits: Dict[str, Any] = {}
    loaded_rows: Dict[str, List[Dict[str, Any]]] = {}

    for rid in args.run_ids:
        fpath = _resolve_run_file(data_dir, rid)
        meta, rows = load_run_rows(fpath)
        model_name = meta.get("model") or (rows[0].get("model") if rows else rid)
        label = f"{rid} ({model_name})"
        audits[rid] = audit_run(rows, label=label)
        loaded_rows[rid] = rows

        print(f"\n=== {label} [{fpath.name}] ===")
        ov = audits[rid]["overall"]
        print(
            f"Overall (n={ov['n']}): Correct={ov['correct_rate']:.3f} | Wrong={ov['wrong_rate']:.3f} | "
            f"Abstain={ov['abstain_rate']:.3f} | ParseErr={ov['parse_error_rate']:.3f} | "
            f"P(Correct|Ans)={ov['em_given_answered'] if ov['em_given_answered'] is not None else 'N/A'}"
        )
        for k, stats in audits[rid]["by_length_and_position"].items():
            p_ans = f"{stats['em_given_answered']:.3f}" if stats["em_given_answered"] is not None else "N/A"
            print(
                f"  {k:16s} n={stats['n']:4d} | C={stats['correct_rate']:.3f} W={stats['wrong_rate']:.3f} "
                f"A={stats['abstain_rate']:.3f} P={stats['parse_error_rate']:.3f} | P(C|Ans)={p_ans} (n_ans={stats['n_answered']})"
            )
        rpa = audits[rid]["rendered_prompt_audit"]
        print(
            f"  Rendered prompt check: present={rpa['rendered_context_present']}/{rpa['n_rows']}, "
            f"header_mismatches={rpa['chunk_header_mismatches']}, sha256={str(rpa['manifest_sha256'])[:16]}"
        )

    output: Dict[str, Any] = {"runs": audits}
    if args.forced_pair:
        b_id, f_id = args.forced_pair
        b_rows = loaded_rows.get(b_id) or load_run_rows(_resolve_run_file(data_dir, b_id))[1]
        f_rows = loaded_rows.get(f_id) or load_run_rows(_resolve_run_file(data_dir, f_id))[1]
        conv = compare_forced_answer_conversion(b_rows, f_rows)
        output["forced_answer_conversion"] = conv
        print(f"\n=== Forced-Answer Conversion ({b_id} -> {f_id}) ===")
        print(json.dumps(conv, indent=2))

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"\nSaved audit JSON to {out_path}")


if __name__ == "__main__":
    main()
