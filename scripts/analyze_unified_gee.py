"""Unified Case-Clustered GEE (Liang-Zeger sandwich SEs) + pre-stated TOST equivalence
over arbitrary (model, length, k_hard_negatives, position_bin) cells.

Pure NumPy implementation (zero statsmodels/scipy dependency) so it runs identically
across offline sandboxes and local Windows/Linux environments.

Usage:
    PYTHONPATH=src python scripts/analyze_unified_gee.py \
      --cell model=qwen3.5:4b,length=10,k=8,path=data/empirical_results/run_884a10f840ef_qwen3.5_4b.json \
      --cell model=qwen3.5:4b,length=40,k=8,path=data/empirical_results/run_1e3678900320_qwen3.5_4b.json \
      --cell model=qwen3.5:4b,length=40,k=38,path=data/empirical_results/run_884a10f840ef_qwen3.5_4b.json \
      --cell model=gemma3:4b,length=10,k=8,path=data/empirical_results/run_f62beaaf7797_gemma3_4b.json \
      --cell model=gemma3:4b,length=40,k=8,path=data/empirical_results/run_41ad214a48a8_gemma3_4b.json \
      --cell model=gemma3:4b,length=40,k=38,path=data/empirical_results/run_f62beaaf7797_gemma3_4b.json \
      --ref-model qwen3.5:4b --corr exchangeable --tost-margin 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from positionscope.evaluation.stats import tost_paired_equivalence


def _normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def fit_clustered_gee(
    y: np.ndarray,
    X: np.ndarray,
    clusters: Sequence[str],
    feature_names: Sequence[str],
    *,
    corr: str = "exchangeable",
    max_iter: int = 25,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Fit Gaussian/linear-probability GEE with Liang-Zeger sandwich cluster-robust SEs.

    Supports working correlation structures: 'independence' and 'exchangeable'.
    """
    n, p = X.shape
    if len(y) != n or len(clusters) != n:
        raise ValueError("y, X, and clusters must have identical lengths.")
    if corr not in ("independence", "exchangeable"):
        raise ValueError("corr must be 'independence' or 'exchangeable'.")

    cluster_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, cid in enumerate(clusters):
        cluster_indices[str(cid)].append(idx)
    groups = [np.array(idxs, dtype=int) for idxs in cluster_indices.values()]
    n_clusters = len(groups)

    # Initial OLS fit (independence working correlation)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    rho = 0.0

    def _inv_exch(m: int, r: float) -> np.ndarray:
        if m == 1 or abs(r) < 1e-10:
            return np.eye(m, dtype=float)
        # Sherman-Morrison inverse of (1 - r) I + r 1 1^T
        a = 1.0 / (1.0 - r)
        b = -r / ((1.0 - r) * (1.0 + (m - 1) * r))
        mat = np.full((m, m), b, dtype=float)
        np.fill_diagonal(mat, a + b)
        return mat

    if corr == "exchangeable":
        for _ in range(max_iter):
            resid = y - X @ beta
            phi = float(np.dot(resid, resid)) / max(n - p, 1)
            if phi <= 1e-12:
                break

            # Estimate exchangeable working correlation rho from within-cluster residual pairs
            pair_sum = 0.0
            pair_count = 0
            for g in groups:
                m = len(g)
                if m < 2:
                    continue
                rg = resid[g]
                s = float(np.sum(rg))
                pair_sum += 0.5 * (s * s - float(np.dot(rg, rg)))
                pair_count += m * (m - 1) // 2

            max_m = max(len(g) for g in groups)
            lower_bound = -1.0 / max(max_m - 1, 1) + 1e-4
            if pair_count > 0:
                rho_est = (pair_sum / max(pair_count - p, 1)) / phi
                rho = float(np.clip(rho_est, lower_bound, 0.95))
            else:
                rho = 0.0

            lhs = np.zeros((p, p), dtype=float)
            rhs = np.zeros(p, dtype=float)
            for g in groups:
                Xg = X[g]
                yg = y[g]
                Wg = _inv_exch(len(g), rho)
                XtW = Xg.T @ Wg
                lhs += XtW @ Xg
                rhs += XtW @ yg

            beta_new = np.linalg.pinv(lhs) @ rhs
            if float(np.max(np.abs(beta_new - beta))) < tol:
                beta = beta_new
                break
            beta = beta_new

    # Liang-Zeger sandwich covariance: B^{-1} M B^{-1}
    resid = y - X @ beta
    bread = np.zeros((p, p), dtype=float)
    meat = np.zeros((p, p), dtype=float)
    for g in groups:
        Xg = X[g]
        rg = resid[g]
        Wg = _inv_exch(len(g), rho) if corr == "exchangeable" else np.eye(len(g), dtype=float)
        XtW = Xg.T @ Wg
        bread += XtW @ Xg
        score_g = XtW @ rg
        meat += np.outer(score_g, score_g)

    bread_inv = np.linalg.pinv(bread)
    # Small-sample cluster DOF correction: G / (G - 1)
    dof_scale = n_clusters / max(n_clusters - 1, 1)
    cov = dof_scale * (bread_inv @ meat @ bread_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    terms: List[Dict[str, Any]] = []
    for name, b, s in zip(feature_names, beta, se):
        z = float(b / s) if s > 1e-12 else 0.0
        pval = _normal_two_sided_p(z) if s > 1e-12 else 1.0
        terms.append(
            {
                "term": str(name),
                "estimate": round(float(b), 6),
                "robust_se": round(float(s), 6),
                "z_stat": round(z, 4),
                "p_value": round(pval, 6),
                "ci95": [round(float(b - 1.959964 * s), 6), round(float(b + 1.959964 * s), 6)],
            }
        )

    return {
        "n_observations": int(n),
        "n_clusters": int(n_clusters),
        "working_correlation": corr,
        "estimated_rho": round(float(rho), 6),
        "terms": terms,
    }


def _load_rows(path: Path, filter_length: Optional[int] = None) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload["results"] if isinstance(payload, dict) and "results" in payload else payload
    else:
        with path.open("r", encoding="utf-8", newline="") as fh:
            raw = list(csv.DictReader(fh))
    rows = [r for r in raw if str(r.get("status", "completed")) == "completed"]
    if filter_length is not None:
        rows = [
            r for r in rows
            if r.get("context_length_chunks") not in (None, "")
            and int(float(r["context_length_chunks"])) == filter_length
        ]
    return rows


def build_design_matrix(
    records: List[Dict[str, Any]],
    ref_model: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Build unified design matrix with model, length, k_hard, position_bin, and model interactions."""
    models = sorted({str(r["model"]) for r in records})
    if ref_model not in models:
        ref_model = models[0]
    other_models = [m for m in models if m != ref_model]

    feature_names: List[str] = [
        "intercept",
        "is_long_40",
        "k_hard_per_10",
        "pos_norm",
        "pos_quad_mid",
    ]
    for m in other_models:
        feature_names.extend(
            [
                f"model[{m}]",
                f"model[{m}]:is_long_40",
                f"model[{m}]:k_hard_per_10",
                f"model[{m}]:pos_norm",
            ]
        )

    X_rows: List[List[float]] = []
    y_em: List[float] = []
    y_f1: List[float] = []
    clusters: List[str] = []

    for r in records:
        is_long = 1.0 if int(r["length"]) >= 40 else 0.0
        k_scaled = float(r["k"]) / 10.0
        pos_norm = float(r["pos_bin"]) / 100.0
        pos_quad = 4.0 * pos_norm * (1.0 - pos_norm)  # peaks at 1.0 in middle (50%), 0 at edges
        row_vec = [1.0, is_long, k_scaled, pos_norm, pos_quad]
        for m in other_models:
            ind = 1.0 if str(r["model"]) == m else 0.0
            row_vec.extend([ind, ind * is_long, ind * k_scaled, ind * pos_norm])
        X_rows.append(row_vec)
        y_em.append(float(r["em"]))
        y_f1.append(float(r["f1"]))
        clusters.append(str(r["case_id"]))

    return (
        np.array(X_rows, dtype=float),
        np.array(y_em, dtype=float),
        np.array(y_f1, dtype=float),
        clusters,
        feature_names,
    )


def _parse_cell_spec(spec: str) -> Dict[str, Any]:
    out: Dict[str, str] = {}
    for part in spec.split(","):
        if "=" not in part:
            raise ValueError(f"Invalid --cell part '{part}'; expected key=value")
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    required = ("model", "length", "k", "path")
    for req in required:
        if req not in out:
            raise ValueError(f"--cell missing required key '{req}'")
    return {
        "label": out.get("label") or f"{out['model']}_L{out['length']}_k{out['k']}",
        "model": out["model"],
        "length": int(out["length"]),
        "k": int(out["k"]),
        "path": Path(out["path"]),
    }


def _case_means(rows: List[Dict[str, Any]], metric_key: str) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        buckets[str(r["case_id"])].append(float(r.get(metric_key, 0.0) or 0.0))
    return {cid: sum(vals) / len(vals) for cid, vals in buckets.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Case-Clustered GEE + TOST Equivalence Analysis")
    parser.add_argument(
        "--cell",
        action="append",
        required=True,
        help="Cell spec: model=...,length=...,k=...,path=...[,label=...]",
    )
    parser.add_argument("--ref-model", type=str, default="qwen3.5:4b")
    parser.add_argument("--corr", choices=["independence", "exchangeable"], default="exchangeable")
    parser.add_argument("--tost", action="append", default=[], help="Pair of cell labels 'A:B' for paired TOST")
    parser.add_argument("--tost-margin", type=float, default=0.05)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    cells = [_parse_cell_spec(s) for s in args.cell]
    records: List[Dict[str, Any]] = []
    cell_rows_map: Dict[str, List[Dict[str, Any]]] = {}

    for cell in cells:
        rows = _load_rows(cell["path"], filter_length=cell["length"])
        cell_rows_map[cell["label"]] = rows
        for r in rows:
            req_pos = r.get("requested_position")
            if req_pos in (None, ""):
                continue
            records.append(
                {
                    "case_id": str(r["case_id"]),
                    "model": cell["model"],
                    "length": cell["length"],
                    "k": cell["k"],
                    "pos_bin": int(float(req_pos)),
                    "em": float(r.get("answer_exact_match", 0.0) or 0.0),
                    "f1": float(r.get("answer_f1", 0.0) or 0.0),
                }
            )

    X, y_em, y_f1, clusters, feature_names = build_design_matrix(records, ref_model=args.ref_model)
    gee_em = fit_clustered_gee(y_em, X, clusters, feature_names, corr=args.corr)
    gee_f1 = fit_clustered_gee(y_f1, X, clusters, feature_names, corr=args.corr)

    tost_results: Dict[str, Any] = {}
    for pair in args.tost:
        if ":" not in pair:
            raise ValueError(f"Invalid --tost '{pair}'; expected 'labelA:labelB'")
        a_lbl, b_lbl = pair.split(":", 1)
        a_em = _case_means(cell_rows_map[a_lbl], "answer_exact_match")
        b_em = _case_means(cell_rows_map[b_lbl], "answer_exact_match")
        a_f1 = _case_means(cell_rows_map[a_lbl], "answer_f1")
        b_f1 = _case_means(cell_rows_map[b_lbl], "answer_f1")
        shared = sorted(set(a_em.keys()) & set(b_em.keys()))
        tost_results[pair] = {
            "em": tost_paired_equivalence([a_em[c] - b_em[c] for c in shared], margin=args.tost_margin),
            "f1": tost_paired_equivalence([a_f1[c] - b_f1[c] for c in shared], margin=args.tost_margin),
        }

    result = {
        "ref_model": args.ref_model,
        "gee_em": gee_em,
        "gee_f1": gee_f1,
        "tost_margin": args.tost_margin,
        "tost_results": tost_results,
    }
    print(json.dumps(result, indent=2))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
