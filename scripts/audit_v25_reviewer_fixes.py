"""Zero-GPU Reviewer Audit Script (v25):
1. Counts string-typed JSON boolean `"abstained": "false"` occurrences in stored raw responses.
2. Rescores stored runs with standard SQuAD/HotpotQA article-stripping EM and Token F1.
3. Computes fixed-cohort Mode B paired reader degradation on the identical `BothGold@k=10`
   case set (eliminating case-mix confounding) and tests cross-model `(k=40 - k=10)` slope differences.

Usage:
    PYTHONPATH=src python scripts/audit_v25_reviewer_fixes.py \
      --dir data/empirical_results \
      --db storage/positionscope.db \
      --mode-b-runs run_4a3a4a0ce984 run_7e9dac338441 run_d7675291afc2 \
      --out-json data/empirical_results/v25_reviewer_audit.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from positionscope.evaluation.answer_metrics import exact_match_hotpotqa, token_f1_hotpotqa
from positionscope.evaluation.stats import (
    bootstrap_mean_ci,
    holm_bonferroni,
    paired_permutation_p_value,
)


def audit_string_booleans_in_db(db_path: Path) -> Dict[str, Any]:
    """Scan all stored raw_response JSON strings in SQLite for string-typed 'abstained' values."""
    if not db_path.exists():
        return {"db_found": False}
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT run_id, model, raw_response, abstained FROM test_case_results WHERE status = 'completed'"
        ).fetchall()
    finally:
        conn.close()

    total = len(rows)
    str_false = 0
    str_true = 0
    by_model: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "str_false": 0, "str_true": 0})
    for r in rows:
        m = str(r["model"])
        by_model[m]["total"] += 1
        raw = r["raw_response"] or ""
        if not raw:
            continue
        try:
            obj = json.loads(raw.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("abstained"), str):
            val = obj["abstained"].strip().lower()
            if val == "false":
                str_false += 1
                by_model[m]["str_false"] += 1
            elif val == "true":
                str_true += 1
                by_model[m]["str_true"] += 1

    return {
        "db_found": True,
        "total_completed_rows": total,
        "string_abstained_false_count": str_false,
        "string_abstained_true_count": str_true,
        "by_model": dict(by_model),
    }


def rescore_hotpotqa_standard(data_dir: Path, run_ids: List[str]) -> Dict[str, Any]:
    """Rescore runs using standard HotpotQA article-stripping EM and Token F1."""
    out: Dict[str, Any] = {}
    for rid in run_ids:
        matches = sorted(data_dir.glob(f"{rid}*.json"))
        if not matches:
            continue
        payload = json.loads(matches[0].read_text(encoding="utf-8"))
        meta = payload.get("run", {})
        by_len: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in payload["results"]:
            if str(r.get("status", "completed")) == "completed":
                by_len[int(float(r["context_length_chunks"]))].append(r)

        len_summary: Dict[str, Any] = {}
        for cl, rows in sorted(by_len.items()):
            n = len(rows)
            orig_em = sum(float(r.get("answer_exact_match") or 0.0) for r in rows) / n
            orig_f1 = sum(float(r.get("answer_f1") or 0.0) for r in rows) / n
            std_em = sum(exact_match_hotpotqa(str(r.get("predicted_answer") or ""), str(r.get("gold_answer") or "")) for r in rows) / n
            std_f1 = sum(token_f1_hotpotqa(str(r.get("predicted_answer") or ""), str(r.get("gold_answer") or "")) for r in rows) / n
            len_summary[str(cl)] = {
                "n": n,
                "orig_em": round(orig_em, 4),
                "hotpotqa_std_em": round(std_em, 4),
                "delta_em": round(std_em - orig_em, 4),
                "orig_f1": round(orig_f1, 4),
                "hotpotqa_std_f1": round(std_f1, 4),
                "delta_f1": round(std_f1 - orig_f1, 4),
            }
        out[rid] = {"model": meta.get("model"), "experiment_name": meta.get("experiment_name"), "by_length": len_summary}
    return out


def analyze_fixed_cohort_mode_b(data_dir: Path, run_ids: List[str]) -> Dict[str, Any]:
    """Fixed-cohort paired Mode B reader drop on BothGold@k=10 + cross-model (k=40 - k=10) test."""
    loaded: Dict[str, Dict[str, Any]] = {}
    cohort_cases: set[str] | None = None

    for rid in run_ids:
        matches = sorted(data_dir.glob(f"{rid}*.json"))
        if not matches:
            raise FileNotFoundError(f"Mode B run {rid} not found in {data_dir}")
        payload = json.loads(matches[0].read_text(encoding="utf-8"))
        model = str(payload.get("run", {}).get("model") or rid)
        by_k: Dict[int, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in payload["results"]:
            if str(r.get("status", "completed")) == "completed":
                k = int(float(r["context_length_chunks"]))
                by_k[k][str(r["case_id"])] = r
        loaded[model] = {"run_id": rid, "by_k": by_k}
        bg10 = {
            cid for cid, r in by_k[10].items()
            if float(r.get("retrieval_recall_at_k") or 0.0) >= 0.999
        }
        cohort_cases = bg10 if cohort_cases is None else (cohort_cases & bg10)

    cohort = sorted(cohort_cases or set())
    fixed_cohort_summary: Dict[str, Any] = {}
    overall_slopes_em: Dict[str, Dict[str, float]] = {}
    overall_slopes_f1: Dict[str, Dict[str, float]] = {}

    for model, info in loaded.items():
        by_k = info["by_k"]
        em10 = [float(by_k[10][c]["answer_exact_match"]) for c in cohort]
        em20 = [float(by_k[20][c]["answer_exact_match"]) for c in cohort]
        em40 = [float(by_k[40][c]["answer_exact_match"]) for c in cohort]
        f1_10 = [float(by_k[10][c]["answer_f1"]) for c in cohort]
        f1_40 = [float(by_k[40][c]["answer_f1"]) for c in cohort]

        d_em = [b - a for a, b in zip(em10, em40)]
        d_f1 = [b - a for a, b in zip(f1_10, f1_40)]
        fixed_cohort_summary[model] = {
            "n_fixed_cohort": len(cohort),
            "em_k10": round(sum(em10) / len(cohort), 4),
            "em_k20": round(sum(em20) / len(cohort), 4),
            "em_k40": round(sum(em40) / len(cohort), 4),
            "paired_k40_minus_k10_em": round(sum(d_em) / len(cohort), 4),
            "paired_k40_minus_k10_em_ci95": list(bootstrap_mean_ci(d_em, n_bootstrap=10000, seed=42) or []),
            "paired_k40_minus_k10_em_p": paired_permutation_p_value(d_em, n_permutations=10000, seed=42),
            "f1_k10": round(sum(f1_10) / len(cohort), 4),
            "f1_k40": round(sum(f1_40) / len(cohort), 4),
            "paired_k40_minus_k10_f1": round(sum(d_f1) / len(cohort), 4),
            "paired_k40_minus_k10_f1_ci95": list(bootstrap_mean_ci(d_f1, n_bootstrap=10000, seed=42) or []),
            "paired_k40_minus_k10_f1_p": paired_permutation_p_value(d_f1, n_permutations=10000, seed=42),
        }

        all_cases = sorted(set(by_k[10]) & set(by_k[40]))
        overall_slopes_em[model] = {
            c: float(by_k[40][c]["answer_exact_match"]) - float(by_k[10][c]["answer_exact_match"])
            for c in all_cases
        }
        overall_slopes_f1[model] = {
            c: float(by_k[40][c]["answer_f1"]) - float(by_k[10][c]["answer_f1"])
            for c in all_cases
        }

    # Cross-model interaction test on overall (k=40 - k=10) slope
    models = list(loaded.keys())
    pair_rows: List[Dict[str, Any]] = []
    p_raws: List[float] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i], models[j]
            shared = sorted(set(overall_slopes_em[ma]) & set(overall_slopes_em[mb]))
            dd_em = [overall_slopes_em[mb][c] - overall_slopes_em[ma][c] for c in shared]
            dd_f1 = [overall_slopes_f1[mb][c] - overall_slopes_f1[ma][c] for c in shared]
            p_em = paired_permutation_p_value(dd_em, n_permutations=10000, seed=42)
            p_f1 = paired_permutation_p_value(dd_f1, n_permutations=10000, seed=42)
            p_raws.extend([p_em, p_f1])
            pair_rows.append(
                {
                    "pair": f"{mb} - {ma}",
                    "n_cases": len(shared),
                    "slope_diff_em": round(sum(dd_em) / len(shared), 4),
                    "slope_diff_em_ci95": list(bootstrap_mean_ci(dd_em, n_bootstrap=10000, seed=42) or []),
                    "p_em": p_em,
                    "slope_diff_f1": round(sum(dd_f1) / len(shared), 4),
                    "slope_diff_f1_ci95": list(bootstrap_mean_ci(dd_f1, n_bootstrap=10000, seed=42) or []),
                    "p_f1": p_f1,
                }
            )
    p_holm = holm_bonferroni(p_raws)
    for idx, row in enumerate(pair_rows):
        row["p_em_holm"] = p_holm[2 * idx]
        row["p_f1_holm"] = p_holm[2 * idx + 1]

    return {
        "fixed_cohort_both_gold_at_k10": fixed_cohort_summary,
        "cross_model_k40_minus_k10_slope_tests": pair_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-GPU v25 reviewer audit")
    parser.add_argument("--dir", type=str, default="data/empirical_results")
    parser.add_argument("--db", type=str, default="storage/positionscope.db")
    parser.add_argument(
        "--rescore-runs",
        nargs="+",
        default=[
            "run_884a10f840ef",
            "run_1e3678900320",
            "run_2b5a87f5c8cb",
            "run_a5c6806f7833",
            "run_f62beaaf7797",
            "run_41ad214a48a8",
            "run_acce08cf9ec5",
            "run_3784f1756736",
            "run_0ae03537774a",
            "run_73f48ffc2abd",
            "run_3f223ac77ab6",
        ],
    )
    parser.add_argument(
        "--mode-b-runs",
        nargs="+",
        default=["run_4a3a4a0ce984", "run_7e9dac338441", "run_d7675291afc2"],
    )
    parser.add_argument("--out-json", type=str, default="data/empirical_results/v25_reviewer_audit.json")
    args = parser.parse_args()

    result = {
        "string_boolean_parser_audit": audit_string_booleans_in_db(Path(args.db)),
        "hotpotqa_standard_rescoring": rescore_hotpotqa_standard(Path(args.dir), args.rescore_runs),
        "mode_b_fixed_cohort_and_slope_tests": analyze_fixed_cohort_mode_b(Path(args.dir), args.mode_b_runs),
    }
    print(json.dumps(result, indent=2))
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved v25 reviewer audit to {out_path}")


if __name__ == "__main__":
    main()
