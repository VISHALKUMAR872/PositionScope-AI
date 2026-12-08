"""Export a stratified, blind 150-answer human audit sample (CSV) + hidden key JSON,
and score completed two-annotator CSVs with Cohen's kappa and EM/F1 validation.

Export usage:
    PYTHONPATH=src python scripts/human_audit.py export \
      --dir data/empirical_results \
      --run-ids run_884a10f840ef run_2b5a87f5c8cb run_f62beaaf7797 run_41ad214a48a8 run_acce08cf9ec5 \
      --n-total 150 --seed 42 \
      --out-csv data/empirical_results/human_audit_150_blind.csv \
      --key-json data/empirical_results/human_audit_150_key.json

Score usage:
    PYTHONPATH=src python scripts/human_audit.py score \
      --annotated-csv data/empirical_results/human_audit_150_annotated.csv \
      --key-json data/empirical_results/human_audit_150_key.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Compute binary/categorical Cohen's kappa between two equal-length label sequences."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        raise ValueError("Label sequences must be non-empty and equal length.")
    cats = sorted(set(labels_a) | set(labels_b))
    p_o = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    p_e = sum(
        (sum(1 for a in labels_a if a == c) / n) * (sum(1 for b in labels_b if b == c) / n)
        for c in cats
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 6)


def _outcome_bucket(row: Dict[str, Any]) -> str:
    if float(row.get("answer_exact_match") or 0.0) >= 1.0:
        return "correct"
    abstained = bool(row.get("abstained"))
    pred = str(row.get("predicted_answer") or "").strip().lower()
    if abstained or not pred or "not enough information" in pred or "do not have enough" in pred:
        return "abstain"
    return "wrong"


def build_stratified_audit_sample(
    pool: List[Dict[str, Any]],
    *,
    n_total: int = 150,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Stratify by (model, outcome) and return (blind_rows, key_rows)."""
    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for item in pool:
        strata[(str(item["model"]), _outcome_bucket(item))].append(item)

    keys = sorted(strata.keys())
    for k in keys:
        rng.shuffle(strata[k])

    selected: List[Dict[str, Any]] = []
    # Round-robin proportional allocation across non-empty strata
    idx_map = {k: 0 for k in keys}
    while len(selected) < n_total:
        progressed = False
        for k in keys:
            if len(selected) >= n_total:
                break
            if idx_map[k] < len(strata[k]):
                selected.append(strata[k][idx_map[k]])
                idx_map[k] += 1
                progressed = True
        if not progressed:
            break

    rng.shuffle(selected)
    blind_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    for i, item in enumerate(selected, start=1):
        aid = f"AUD_{i:03d}"
        blind_rows.append(
            {
                "audit_id": aid,
                "question": item.get("question", ""),
                "gold_answer": item.get("gold_answer", ""),
                "predicted_answer": item.get("predicted_answer", ""),
                "annotator_1_correct": "",
                "annotator_1_abstain": "",
                "annotator_2_correct": "",
                "annotator_2_abstain": "",
                "notes": "",
            }
        )
        key_rows.append(
            {
                "audit_id": aid,
                "run_id": item.get("run_id"),
                "model": item.get("model"),
                "case_id": item.get("case_id"),
                "context_length_chunks": item.get("context_length_chunks"),
                "requested_position": item.get("requested_position"),
                "auto_em": float(item.get("answer_exact_match") or 0.0),
                "auto_f1": float(item.get("answer_f1") or 0.0),
                "auto_outcome": _outcome_bucket(item),
            }
        )
    return blind_rows, key_rows


def score_annotated_audit(
    annotated_rows: List[Dict[str, Any]],
    key_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute inter-annotator Cohen's kappa and automatic EM/abstention agreement."""
    key_map = {r["audit_id"]: r for r in key_rows}
    a1_c, a2_c, a1_a, a2_a = [], [], [], []
    auto_c, human_c, auto_a, human_a = [], [], [], []

    for row in annotated_rows:
        aid = row["audit_id"]
        if aid not in key_map:
            continue
        c1, c2 = int(row["annotator_1_correct"]), int(row["annotator_2_correct"])
        ab1, ab2 = int(row["annotator_1_abstain"]), int(row["annotator_2_abstain"])
        a1_c.append(c1)
        a2_c.append(c2)
        a1_a.append(ab1)
        a2_a.append(ab2)

        # Consensus label where both annotators agree
        if c1 == c2:
            human_c.append(c1)
            auto_c.append(1 if key_map[aid]["auto_em"] >= 1.0 else 0)
        if ab1 == ab2:
            human_a.append(ab1)
            auto_a.append(1 if key_map[aid]["auto_outcome"] == "abstain" else 0)

    n = len(a1_c)
    return {
        "n_annotated": n,
        "correctness_agreement": round(sum(x == y for x, y in zip(a1_c, a2_c)) / max(n, 1), 6),
        "correctness_cohens_kappa": cohens_kappa(a1_c, a2_c) if n else None,
        "abstention_agreement": round(sum(x == y for x, y in zip(a1_a, a2_a)) / max(n, 1), 6),
        "abstention_cohens_kappa": cohens_kappa(a1_a, a2_a) if n else None,
        "auto_em_vs_human_agreement": (
            round(sum(x == y for x, y in zip(auto_c, human_c)) / len(human_c), 6) if human_c else None
        ),
        "auto_em_vs_human_kappa": cohens_kappa(auto_c, human_c) if human_c else None,
        "auto_abstain_vs_human_agreement": (
            round(sum(x == y for x, y in zip(auto_a, human_a)) / len(human_a), 6) if human_a else None
        ),
        "auto_abstain_vs_human_kappa": cohens_kappa(auto_a, human_a) if human_a else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind 150-answer human audit exporter and kappa scorer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    exp = sub.add_parser("export")
    exp.add_argument("--dir", type=str, default="data/empirical_results")
    exp.add_argument("--run-ids", nargs="+", required=True)
    exp.add_argument("--n-total", type=int, default=150)
    exp.add_argument("--seed", type=int, default=42)
    exp.add_argument("--out-csv", type=str, required=True)
    exp.add_argument("--key-json", type=str, required=True)

    sc = sub.add_parser("score")
    sc.add_argument("--annotated-csv", type=str, required=True)
    sc.add_argument("--key-json", type=str, required=True)

    args = parser.parse_args()
    if args.cmd == "export":
        data_dir = Path(args.dir)
        pool: List[Dict[str, Any]] = []
        for rid in args.run_ids:
            matches = sorted(data_dir.glob(f"{rid}*.json"))
            if not matches:
                raise FileNotFoundError(f"No JSON found for {rid} in {data_dir}")
            payload = json.loads(matches[0].read_text(encoding="utf-8"))
            for r in payload["results"]:
                if str(r.get("status", "completed")) == "completed":
                    pool.append(r)
        blind_rows, key_rows = build_stratified_audit_sample(pool, n_total=args.n_total, seed=args.seed)
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(blind_rows[0].keys()))
            writer.writeheader()
            writer.writerows(blind_rows)
        key_path = Path(args.key_json)
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_text(json.dumps(key_rows, indent=2), encoding="utf-8")
        print(f"Exported {len(blind_rows)} blind audit rows to {out_csv} and key to {key_path}")
    else:
        with Path(args.annotated_csv).open("r", encoding="utf-8", newline="") as fh:
            annotated = list(csv.DictReader(fh))
        key_rows = json.loads(Path(args.key_json).read_text(encoding="utf-8"))
        print(json.dumps(score_annotated_audit(annotated, key_rows), indent=2))


if __name__ == "__main__":
    main()
