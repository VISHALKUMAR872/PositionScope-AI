"""Position-bias summary metrics and operational aggregations."""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from positionscope.evaluation.stats import (
    MIN_CI_SAMPLE_SIZE,
    bootstrap_mean_ci,
    clustered_bootstrap_mean_ci,
    holm_bonferroni,
    paired_permutation_p_value,
)
from positionscope.schemas import TestCaseResult

DEFAULT_POSITION_BINS = (0, 25, 50, 75, 100)
MIN_BIN_SAMPLES_FOR_SUMMARY = 5


def assign_position_bin(
    actual_position: Optional[float],
    bins: Sequence[int] = DEFAULT_POSITION_BINS,
) -> Optional[int]:
    """Map an actual normalized position in [0.0, 1.0] to the nearest percentage bin."""
    if actual_position is None:
        return None
    pct = actual_position * 100.0
    return min(bins, key=lambda b: abs(b - pct))


def compute_position_bias_summary(
    results: Sequence[TestCaseResult],
    *,
    bins: Sequence[int] = DEFAULT_POSITION_BINS,
    use_actual_bin: bool = True,
    min_bin_samples: int = MIN_BIN_SAMPLES_FOR_SUMMARY,
    exclude_dual_edge_in_pooled: bool = True,
) -> Dict[str, Any]:
    """Compute position-wise EM/F1, edge-to-middle gap, and position range.

    Definitions (Section 10.5 of PROJECT.md):
    - Edge-to-middle gap = mean(accuracy_at_0%, accuracy_at_100%) - accuracy_at_50%.
      Returns None if middle (50%) or both edge bins have fewer than `min_bin_samples`.
    - Position range = max(eligible_bin_means) - min(eligible_bin_means) over bins
      with at least `min_bin_samples` observations. Returns None if fewer than 2 bins qualify.
    - In multi-strategy pooled summaries, `balanced_edge` is excluded by default because
      dual-edge placement averages 0% and 100% midpoints to ~0.50, contaminating the 50% bin.
    - Empty bins are returned as None (rendered as 'N/A' in UI, never as 0.0).
    """
    bin_em: Dict[int, List[float]] = {b: [] for b in bins}
    bin_f1: Dict[int, List[float]] = {b: [] for b in bins}
    bin_actual_pos: Dict[int, List[float]] = {b: [] for b in bins}
    bin_rows: Dict[int, List[TestCaseResult]] = {b: [] for b in bins}

    completed_all = [r for r in results if r.status == "completed"]
    strategies_present = {r.strategy for r in completed_all}
    excluded_strategies: List[str] = []
    if exclude_dual_edge_in_pooled and len(strategies_present) > 1 and "balanced_edge" in strategies_present:
        completed = [r for r in completed_all if r.strategy != "balanced_edge"]
        excluded_strategies.append("balanced_edge")
    else:
        completed = completed_all

    for res in completed:
        if use_actual_bin and res.actual_position is not None:
            b = assign_position_bin(res.actual_position, bins=bins)
        else:
            b = res.requested_position
        if b is None or b not in bin_em:
            continue
        bin_em[b].append(res.answer_exact_match)
        bin_f1[b].append(res.answer_f1)
        bin_rows[b].append(res)
        if res.actual_position is not None:
            bin_actual_pos[b].append(res.actual_position)

    em_by_bin: Dict[int, Optional[float]] = {}
    f1_by_bin: Dict[int, Optional[float]] = {}
    em_ci95_by_bin: Dict[int, Optional[Tuple[float, float]]] = {}
    f1_ci95_by_bin: Dict[int, Optional[Tuple[float, float]]] = {}
    counts_by_bin: Dict[int, int] = {}
    mean_actual_by_bin: Dict[int, Optional[float]] = {}

    for b in bins:
        n = len(bin_em[b])
        counts_by_bin[b] = n
        em_by_bin[b] = round(sum(bin_em[b]) / n, 6) if n > 0 else None
        f1_by_bin[b] = round(sum(bin_f1[b]) / n, 6) if n > 0 else None
        em_ci95_by_bin[b] = clustered_bootstrap_mean_ci(bin_rows[b], metric="answer_exact_match") if n >= MIN_CI_SAMPLE_SIZE else None
        f1_ci95_by_bin[b] = clustered_bootstrap_mean_ci(bin_rows[b], metric="answer_f1") if n >= MIN_CI_SAMPLE_SIZE else None
        mean_actual_by_bin[b] = (
            round(sum(bin_actual_pos[b]) / len(bin_actual_pos[b]), 4)
            if bin_actual_pos[b]
            else None
        )

    min_n = max(1, int(min_bin_samples))

    def _edge_to_middle(metric_map: Dict[int, Optional[float]]) -> Optional[float]:
        mid = metric_map.get(50) if counts_by_bin.get(50, 0) >= min_n else None
        valid_edges: List[float] = []
        for e in (0, 100):
            val = metric_map.get(e)
            if val is not None and counts_by_bin.get(e, 0) >= min_n:
                valid_edges.append(val)
        if mid is None or not valid_edges:
            return None
        edge_mean = sum(valid_edges) / len(valid_edges)
        return round(edge_mean - mid, 6)

    def _pos_range(metric_map: Dict[int, Optional[float]]) -> Optional[float]:
        vals = [
            v
            for b, v in metric_map.items()
            if v is not None and counts_by_bin.get(b, 0) >= min_n
        ]
        if len(vals) < 2:
            return None
        return round(max(vals) - min(vals), 6)

    return {
        "n_observations": len(completed),
        "excluded_strategies": excluded_strategies,
        "min_bin_samples": min_n,
        "counts_by_bin": counts_by_bin,
        "em_by_bin": em_by_bin,
        "f1_by_bin": f1_by_bin,
        "em_ci95_by_bin": em_ci95_by_bin,
        "f1_ci95_by_bin": f1_ci95_by_bin,
        "mean_actual_position_by_bin": mean_actual_by_bin,
        "edge_to_middle_gap_em": _edge_to_middle(em_by_bin),
        "position_range_em": _pos_range(em_by_bin),
        "edge_to_middle_gap_f1": _edge_to_middle(f1_by_bin),
        "position_range_f1": _pos_range(f1_by_bin),
    }


def compute_operational_metrics(
    results: Sequence[TestCaseResult],
    *,
    pricing_per_million: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Aggregate latency, token consumption, error rates, and optional user-configured cost."""
    total = len(results)
    if total == 0:
        return {
            "total_records": 0,
            "completed_records": 0,
            "error_rate": 0.0,
            "parse_ok_count": 0,
            "fenced_ok_count": 0,
            "truncated_recovered_count": 0,
            "parse_error_count": 0,
            "parse_ok_rate": 0.0,
            "fenced_ok_rate": 0.0,
            "truncated_recovered_rate": 0.0,
            "strict_json_rate": 0.0,
            "answer_usable_rate": 0.0,
            "parse_error_rate": 0.0,
            "mean_em": None,
            "strict_only_mean_em": None,
            "mean_f1": None,
            "mean_latency_ms": None,
            "median_latency_ms": None,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "total_model_calls": 0,
            "estimated_cost_usd": None,
        }

    completed = [r for r in results if r.status == "completed"]
    errors = [r for r in results if r.status != "completed"]
    parse_ok = [r for r in results if r.parse_status == "ok"]
    fenced_ok = [r for r in results if r.parse_status == "fenced_ok"]
    truncated_recovered = [r for r in results if r.parse_status == "truncated_recovered"]
    parse_errors = [r for r in results if r.parse_status == "parse_error"]
    strict_completed = [r for r in completed if r.parse_status in ("ok", "fenced_ok")]
    latencies = [r.latency_ms for r in results if r.latency_ms is not None]

    prompt_toks = sum(r.prompt_tokens or 0 for r in results)
    comp_toks = sum(r.completion_tokens or 0 for r in results)
    tot_toks = sum(r.total_tokens or ((r.prompt_tokens or 0) + (r.completion_tokens or 0)) for r in results)
    total_calls = sum(r.model_calls for r in results)

    estimated_cost: Optional[float] = None
    if pricing_per_million:
        cost_acc = 0.0
        any_priced = False
        for r in results:
            price_cfg = pricing_per_million.get(r.model)
            if price_cfg:
                any_priced = True
                in_rate = float(price_cfg.get("input", 0.0))
                out_rate = float(price_cfg.get("output", 0.0))
                cost_acc += ((r.prompt_tokens or 0) / 1_000_000.0) * in_rate
                cost_acc += ((r.completion_tokens or 0) / 1_000_000.0) * out_rate
        if any_priced:
            estimated_cost = round(cost_acc, 6)

    return {
        "total_records": total,
        "completed_records": len(completed),
        "error_rate": round(len(errors) / total, 6),
        "parse_ok_count": len(parse_ok),
        "fenced_ok_count": len(fenced_ok),
        "truncated_recovered_count": len(truncated_recovered),
        "parse_error_count": len(parse_errors),
        "parse_ok_rate": round(len(parse_ok) / total, 6),
        "fenced_ok_rate": round(len(fenced_ok) / total, 6),
        "truncated_recovered_rate": round(len(truncated_recovered) / total, 6),
        "strict_json_rate": round((len(parse_ok) + len(fenced_ok)) / total, 6),
        "answer_usable_rate": round((len(parse_ok) + len(fenced_ok) + len(truncated_recovered)) / total, 6),
        "parse_error_rate": round(len(parse_errors) / total, 6),
        "mean_em": round(sum(r.answer_exact_match for r in completed) / len(completed), 6)
        if completed
        else None,
        "strict_only_mean_em": round(sum(r.answer_exact_match for r in strict_completed) / len(strict_completed), 6)
        if strict_completed
        else None,
        "mean_f1": round(sum(r.answer_f1 for r in completed) / len(completed), 6)
        if completed
        else None,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "median_latency_ms": round(statistics.median(latencies), 2) if latencies else None,
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": comp_toks,
        "total_tokens": tot_toks,
        "total_model_calls": total_calls,
        "estimated_cost_usd": estimated_cost,
    }


def compute_grouped_summaries(
    results: Sequence[TestCaseResult],
) -> List[Dict[str, Any]]:
    """Group results by (model, strategy, pipeline_type, context_length_chunks)."""
    groups: Dict[Tuple[str, str, str, int], List[TestCaseResult]] = defaultdict(list)
    for r in results:
        key = (r.model, r.strategy, r.pipeline_type, r.context_length_chunks)
        groups[key].append(r)

    rows: List[Dict[str, Any]] = []
    for (model, strategy, pipeline_type, ctx_len), grp in sorted(groups.items()):
        pos_summary = compute_position_bias_summary(grp)
        ops = compute_operational_metrics(grp)
        rows.append(
            {
                "model": model,
                "strategy": strategy,
                "pipeline_type": pipeline_type,
                "context_length_chunks": ctx_len,
                "n_observations": ops["completed_records"],
                "prompt_tokens_stats": summarize_token_distribution([r.prompt_tokens for r in grp]),
                "context_tokens_stats": summarize_token_distribution([r.context_tokens for r in grp]),
                "mean_em": ops["mean_em"],
                "mean_f1": ops["mean_f1"],
                "edge_to_middle_gap_em": pos_summary["edge_to_middle_gap_em"],
                "position_range_em": pos_summary["position_range_em"],
                "edge_to_middle_gap_f1": pos_summary["edge_to_middle_gap_f1"],
                "position_range_f1": pos_summary["position_range_f1"],
                "mean_latency_ms": ops["mean_latency_ms"],
                "total_tokens": ops["total_tokens"],
                "total_model_calls": ops["total_model_calls"],
                "error_rate": ops["error_rate"],
                "em_by_bin": pos_summary["em_by_bin"],
                "f1_by_bin": pos_summary["f1_by_bin"],
            }
        )
    return rows


def _ols_slope(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom <= 1e-12:
        return None
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    return round(num / denom, 6)


def compute_position_x_length_interaction(
    results: Sequence[TestCaseResult],
    *,
    strategy: Optional[str] = None,
    min_bin_samples: int = MIN_BIN_SAMPLES_FOR_SUMMARY,
    min_bin_balance_ratio: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Analyze how position sensitivity (edge-to-middle gap & end decay) scales with context length.

    - Computes case-level clustered 95% bootstrap CIs (`mean_em_ci95`, `mean_f1_ci95`) per length.
    - Flags geometrically unbalanced lengths (e.g., 5 chunks with 2 evidence passages where
      0% and 100% midpoints snap into 25% and 75%) as `bin_balanced=False` and excludes them
      from `gap_slope_per_10_chunks` and `end_decay_slope_per_10_chunks`.
    """
    filtered = [
        r for r in results
        if r.status == "completed" and (strategy is None or r.strategy == strategy)
    ]
    by_len: Dict[int, List[TestCaseResult]] = defaultdict(list)
    for r in filtered:
        by_len[r.context_length_chunks].append(r)

    rows: List[Dict[str, Any]] = []
    for ctx_len in sorted(by_len.keys()):
        grp = by_len[ctx_len]
        pos_sum = compute_position_bias_summary(grp, min_bin_samples=min_bin_samples)
        ops = compute_operational_metrics(grp)
        counts = pos_sum["counts_by_bin"]
        em_bins = pos_sum["em_by_bin"]
        min_n = max(1, int(min_bin_samples))
        n_unique_cases = len({r.case_id for r in grp})

        populated_counts = [c for c in counts.values() if c > 0]
        expected_per_bin = (sum(populated_counts) / float(len(populated_counts))) if populated_counts else 0.0
        min_required_for_balance = expected_per_bin * min_bin_balance_ratio
        bin_balanced = (
            len(populated_counts) >= 3
            and counts.get(0, 0) >= max(min_n, min_required_for_balance)
            and counts.get(50, 0) >= max(min_n, min_required_for_balance)
            and counts.get(100, 0) >= max(min_n, min_required_for_balance)
        )

        end_decay: Optional[float] = None
        if (
            em_bins.get(0) is not None
            and em_bins.get(100) is not None
            and counts.get(0, 0) >= min_n
            and counts.get(100, 0) >= min_n
        ):
            end_decay = round(float(em_bins[0]) - float(em_bins[100]), 6)

        rows.append(
            {
                "context_length_chunks": ctx_len,
                "n_unique_cases": n_unique_cases,
                "n_observations": ops["completed_records"],
                "mean_em": ops["mean_em"],
                "mean_em_ci95": clustered_bootstrap_mean_ci(grp, metric="answer_exact_match", seed=seed),
                "mean_f1": ops["mean_f1"],
                "mean_f1_ci95": clustered_bootstrap_mean_ci(grp, metric="answer_f1", seed=seed),
                "bin_balanced": bin_balanced,
                "edge_to_middle_gap_em": pos_sum["edge_to_middle_gap_em"],
                "edge_to_middle_gap_f1": pos_sum["edge_to_middle_gap_f1"],
                "end_decay_em": end_decay,
                "position_range_em": pos_sum["position_range_em"],
                "em_by_bin": em_bins,
                "f1_by_bin": pos_sum["f1_by_bin"],
                "counts_by_bin": counts,
                "excluded_strategies": pos_sum["excluded_strategies"],
            }
        )

    balanced_rows = [r for r in rows if r["bin_balanced"]]
    excluded_unbalanced = [r["context_length_chunks"] for r in rows if not r["bin_balanced"]]

    gap_pts = [(float(r["context_length_chunks"]), float(r["edge_to_middle_gap_em"])) for r in balanced_rows if r["edge_to_middle_gap_em"] is not None]
    gap_f1_pts = [(float(r["context_length_chunks"]), float(r["edge_to_middle_gap_f1"])) for r in balanced_rows if r["edge_to_middle_gap_f1"] is not None]
    decay_pts = [(float(r["context_length_chunks"]), float(r["end_decay_em"])) for r in balanced_rows if r["end_decay_em"] is not None]
    em_pts = [(float(r["context_length_chunks"]), float(r["mean_em"])) for r in rows if r["mean_em"] is not None]

    gap_slope = _ols_slope([x for x, _ in gap_pts], [y for _, y in gap_pts])
    gap_f1_slope = _ols_slope([x for x, _ in gap_f1_pts], [y for _, y in gap_f1_pts])
    decay_slope = _ols_slope([x for x, _ in decay_pts], [y for _, y in decay_pts])
    em_slope = _ols_slope([x for x, _ in em_pts], [y for _, y in em_pts])

    return {
        "strategy_filter": strategy,
        "context_lengths": [r["context_length_chunks"] for r in rows],
        "balanced_context_lengths": [r["context_length_chunks"] for r in balanced_rows],
        "excluded_unbalanced_lengths": excluded_unbalanced,
        "by_context_length": rows,
        "gap_slope_per_10_chunks": round(gap_slope * 10.0, 6) if gap_slope is not None else None,
        "gap_f1_slope_per_10_chunks": round(gap_f1_slope * 10.0, 6) if gap_f1_slope is not None else None,
        "end_decay_slope_per_10_chunks": round(decay_slope * 10.0, 6) if decay_slope is not None else None,
        "mean_em_slope_per_10_chunks": round(em_slope * 10.0, 6) if em_slope is not None else None,
    }


def paired_context_length_comparison(
    results: Sequence[TestCaseResult],
    *,
    length_a: int = 20,
    length_b: int = 40,
    strategy: Optional[str] = None,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Paired case-level comparison between two context lengths (e.g., 20 vs. 40 chunks).

    For each unique QA case i present in both lengths, computes:
        delta_em_i = mean_em(length_b, i) - mean_em(length_a, i)
        delta_f1_i = mean_f1(length_b, i) - mean_f1(length_a, i)
    and returns mean paired differences, 95% case-level bootstrap CIs, and paired
    sign-flip permutation p-values.
    """
    by_case_a: Dict[str, List[TestCaseResult]] = defaultdict(list)
    by_case_b: Dict[str, List[TestCaseResult]] = defaultdict(list)

    for r in results:
        if r.status != "completed":
            continue
        if strategy is not None and r.strategy != strategy:
            continue
        if r.context_length_chunks == length_a:
            by_case_a[r.case_id].append(r)
        elif r.context_length_chunks == length_b:
            by_case_b[r.case_id].append(r)

    common_cases = sorted(set(by_case_a.keys()) & set(by_case_b.keys()))
    n_cases = len(common_cases)
    if n_cases == 0:
        return {
            "length_a": length_a,
            "length_b": length_b,
            "strategy_filter": strategy,
            "n_cases": 0,
            "warning": f"No overlapping completed cases between {length_a} and {length_b} chunks.",
        }

    em_a = [sum(r.answer_exact_match for r in by_case_a[cid]) / len(by_case_a[cid]) for cid in common_cases]
    em_b = [sum(r.answer_exact_match for r in by_case_b[cid]) / len(by_case_b[cid]) for cid in common_cases]
    f1_a = [sum(r.answer_f1 for r in by_case_a[cid]) / len(by_case_a[cid]) for cid in common_cases]
    f1_b = [sum(r.answer_f1 for r in by_case_b[cid]) / len(by_case_b[cid]) for cid in common_cases]

    em_diffs = [b - a for a, b in zip(em_a, em_b)]
    f1_diffs = [b - a for a, b in zip(f1_a, f1_b)]

    improved_em = sum(1 for d in em_diffs if d > 1e-9)
    degraded_em = sum(1 for d in em_diffs if d < -1e-9)
    tied_em = n_cases - improved_em - degraded_em

    return {
        "length_a": length_a,
        "length_b": length_b,
        "strategy_filter": strategy,
        "n_cases": n_cases,
        "mean_em_a": round(sum(em_a) / n_cases, 6),
        "mean_em_b": round(sum(em_b) / n_cases, 6),
        "mean_delta_em": round(sum(em_diffs) / n_cases, 6),
        "delta_em_ci95": bootstrap_mean_ci(em_diffs, seed=seed, min_samples=min_ci_samples),
        "em_p_value": paired_permutation_p_value(em_diffs, seed=seed),
        "improved_cases_em": improved_em,
        "degraded_cases_em": degraded_em,
        "tied_cases_em": tied_em,
        "mean_f1_a": round(sum(f1_a) / n_cases, 6),
        "mean_f1_b": round(sum(f1_b) / n_cases, 6),
        "mean_delta_f1": round(sum(f1_diffs) / n_cases, 6),
        "delta_f1_ci95": bootstrap_mean_ci(f1_diffs, seed=seed, min_samples=min_ci_samples),
        "f1_p_value": paired_permutation_p_value(f1_diffs, seed=seed),
    }


def model_x_length_interaction_comparison(
    results_model_a: Sequence[TestCaseResult],
    results_model_b: Sequence[TestCaseResult],
    *,
    length_a: int = 20,
    length_b: int = 40,
    label_a: str = "Model A",
    label_b: str = "Model B",
    strategy: Optional[str] = None,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Difference-in-Differences (Model x Context-Length) interaction over identical QA cases.

    For each unique case i observed in both models at both length_a and length_b, computes:
        delta_A_i = EM(A, length_b, i) - EM(A, length_a, i)
        delta_B_i = EM(B, length_b, i) - EM(B, length_a, i)
        D_i       = delta_B_i - delta_A_i

    Bootstraps D_i over the paired cases (95% CI) and runs a two-sided paired sign-flip
    permutation test to test whether Model B degrades differently from Model A under
    increased context load.
    """
    def _case_means_by_len(items: Sequence[TestCaseResult]) -> Dict[int, Dict[str, Tuple[float, float]]]:
        grouped: Dict[int, Dict[str, List[TestCaseResult]]] = {length_a: defaultdict(list), length_b: defaultdict(list)}
        for r in items:
            if r.status != "completed":
                continue
            if strategy is not None and r.strategy != strategy:
                continue
            if r.context_length_chunks in grouped:
                grouped[r.context_length_chunks][r.case_id].append(r)
        out: Dict[int, Dict[str, Tuple[float, float]]] = {}
        for ln, by_case in grouped.items():
            out[ln] = {
                cid: (
                    sum(x.answer_exact_match for x in rs) / len(rs),
                    sum(x.answer_f1 for x in rs) / len(rs),
                )
                for cid, rs in by_case.items()
            }
        return out

    means_a = _case_means_by_len(results_model_a)
    means_b = _case_means_by_len(results_model_b)

    common_cases = sorted(
        set(means_a[length_a].keys())
        & set(means_a[length_b].keys())
        & set(means_b[length_a].keys())
        & set(means_b[length_b].keys())
    )
    n_cases = len(common_cases)
    if n_cases == 0:
        return {
            "label_a": label_a,
            "label_b": label_b,
            "length_a": length_a,
            "length_b": length_b,
            "n_cases": 0,
            "warning": "No overlapping completed cases across both models and both context lengths.",
        }

    delta_a_em = [means_a[length_b][c][0] - means_a[length_a][c][0] for c in common_cases]
    delta_b_em = [means_b[length_b][c][0] - means_b[length_a][c][0] for c in common_cases]
    did_em = [db - da for da, db in zip(delta_a_em, delta_b_em)]

    delta_a_f1 = [means_a[length_b][c][1] - means_a[length_a][c][1] for c in common_cases]
    delta_b_f1 = [means_b[length_b][c][1] - means_b[length_a][c][1] for c in common_cases]
    did_f1 = [db - da for da, db in zip(delta_a_f1, delta_b_f1)]

    return {
        "label_a": label_a,
        "label_b": label_b,
        "length_a": length_a,
        "length_b": length_b,
        "strategy_filter": strategy,
        "n_cases": n_cases,
        "delta_em_model_a": round(sum(delta_a_em) / n_cases, 6),
        "delta_em_model_a_ci95": bootstrap_mean_ci(delta_a_em, seed=seed, min_samples=min_ci_samples),
        "delta_em_model_b": round(sum(delta_b_em) / n_cases, 6),
        "delta_em_model_b_ci95": bootstrap_mean_ci(delta_b_em, seed=seed, min_samples=min_ci_samples),
        "did_em_b_minus_a": round(sum(did_em) / n_cases, 6),
        "did_em_ci95": bootstrap_mean_ci(did_em, seed=seed, min_samples=min_ci_samples),
        "did_em_p_value": paired_permutation_p_value(did_em, seed=seed),
        "delta_f1_model_a": round(sum(delta_a_f1) / n_cases, 6),
        "delta_f1_model_a_ci95": bootstrap_mean_ci(delta_a_f1, seed=seed, min_samples=min_ci_samples),
        "delta_f1_model_b": round(sum(delta_b_f1) / n_cases, 6),
        "delta_f1_model_b_ci95": bootstrap_mean_ci(delta_b_f1, seed=seed, min_samples=min_ci_samples),
        "did_f1_b_minus_a": round(sum(did_f1) / n_cases, 6),
        "did_f1_ci95": bootstrap_mean_ci(did_f1, seed=seed, min_samples=min_ci_samples),
        "did_f1_p_value": paired_permutation_p_value(did_f1, seed=seed),
    }


def paired_ablation_decomposition(
    results_baseline: Sequence[TestCaseResult],
    results_neutral: Sequence[TestCaseResult],
    *,
    short_length: int = 10,
    long_length: int = 40,
    strategy: Optional[str] = None,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Paired case-level decomposition of Context-Length vs. Distractor-Competition ablation.

    For each unique QA case i present in:
      - short baseline (e.g., 10 chunks, 8 hard distractors),
      - long neutral filler (e.g., 40 chunks, 8 hard distractors + 30 neutral filler),
      - long hard negative (e.g., 40 chunks, 38 hard distractors),
    computes paired case-level differences with 95% percentile bootstrap CIs (B=10,000)
    and two-sided paired sign-flip permutation p-values (R=10,000):
      - length_effect:      Score(40, neutral, i) - Score(10, i)
      - competition_effect: Score(40, hard, i)    - Score(40, neutral, i)
      - total_effect:       Score(40, hard, i)    - Score(10, i)
    """
    def _case_means(items: Sequence[TestCaseResult], target_len: int) -> Dict[str, Tuple[float, float]]:
        by_case: Dict[str, List[TestCaseResult]] = defaultdict(list)
        for r in items:
            if r.status != "completed":
                continue
            if strategy is not None and r.strategy != strategy:
                continue
            if r.context_length_chunks == target_len:
                by_case[r.case_id].append(r)
        return {
            cid: (
                sum(x.answer_exact_match for x in rs) / len(rs),
                sum(x.answer_f1 for x in rs) / len(rs),
            )
            for cid, rs in by_case.items()
        }

    m_short = _case_means(results_baseline, short_length)
    m_long_hard = _case_means(results_baseline, long_length)
    m_long_neutral = _case_means(results_neutral, long_length)

    common = sorted(set(m_short.keys()) & set(m_long_hard.keys()) & set(m_long_neutral.keys()))
    n_cases = len(common)
    if n_cases == 0:
        return {
            "short_length": short_length,
            "long_length": long_length,
            "n_cases": 0,
            "warning": "No overlapping completed cases across short, neutral-filler, and hard-negative conditions.",
        }

    def _summarize(diffs: List[float]) -> Dict[str, Any]:
        return {
            "mean_delta": round(sum(diffs) / n_cases, 6),
            "ci95": bootstrap_mean_ci(diffs, seed=seed, min_samples=min_ci_samples),
            "p_value": paired_permutation_p_value(diffs, seed=seed),
            "improved_cases": sum(1 for d in diffs if d > 1e-9),
            "degraded_cases": sum(1 for d in diffs if d < -1e-9),
            "tied_cases": sum(1 for d in diffs if abs(d) <= 1e-9),
        }

    len_em = [m_long_neutral[c][0] - m_short[c][0] for c in common]
    comp_em = [m_long_hard[c][0] - m_long_neutral[c][0] for c in common]
    tot_em = [m_long_hard[c][0] - m_short[c][0] for c in common]

    len_f1 = [m_long_neutral[c][1] - m_short[c][1] for c in common]
    comp_f1 = [m_long_hard[c][1] - m_long_neutral[c][1] for c in common]
    tot_f1 = [m_long_hard[c][1] - m_short[c][1] for c in common]

    return {
        "short_length": short_length,
        "long_length": long_length,
        "strategy_filter": strategy,
        "n_cases": n_cases,
        "bootstrap_iterations": 10000,
        "permutation_iterations": 10000,
        "means": {
            "short_em": round(sum(m_short[c][0] for c in common) / n_cases, 6),
            "long_neutral_em": round(sum(m_long_neutral[c][0] for c in common) / n_cases, 6),
            "long_hard_em": round(sum(m_long_hard[c][0] for c in common) / n_cases, 6),
            "short_f1": round(sum(m_short[c][1] for c in common) / n_cases, 6),
            "long_neutral_f1": round(sum(m_long_neutral[c][1] for c in common) / n_cases, 6),
            "long_hard_f1": round(sum(m_long_hard[c][1] for c in common) / n_cases, 6),
        },
        "length_effect_neutral_minus_short": {"em": _summarize(len_em), "f1": _summarize(len_f1)},
        "competition_effect_hard_minus_neutral": {"em": _summarize(comp_em), "f1": _summarize(comp_f1)},
        "total_effect_hard_minus_short": {"em": _summarize(tot_em), "f1": _summarize(tot_f1)},
    }


def summarize_token_distribution(values: Sequence[Optional[int]]) -> Dict[str, Optional[float]]:
    """Return min, p25, median, mean, p75, max over non-null token counts."""
    clean = sorted(int(v) for v in values if v is not None)
    n = len(clean)
    if n == 0:
        return {"n": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}

    def _pct(q: float) -> float:
        idx = (n - 1) * q
        lo = int(idx)
        hi = min(n - 1, lo + 1)
        frac = idx - lo
        return round(clean[lo] * (1.0 - frac) + clean[hi] * frac, 1)

    return {
        "n": n,
        "min": clean[0],
        "p25": _pct(0.25),
        "median": _pct(0.50),
        "mean": round(sum(clean) / float(n), 1),
        "p75": _pct(0.75),
        "max": clean[-1],
    }


def verify_ablation_alignment(
    results_baseline: Sequence[TestCaseResult],
    results_neutral: Sequence[TestCaseResult],
    *,
    short_length: int = 10,
    long_length: int = 40,
    strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify exact passage identity, evidence position alignment, and prompt-token distributions
    across short (10), long neutral-filler (40), and long hard-negative (40) ablation conditions.
    """
    def _index(items: Sequence[TestCaseResult], target_len: int) -> Dict[Tuple[str, Optional[int]], TestCaseResult]:
        out: Dict[Tuple[str, Optional[int]], TestCaseResult] = {}
        for r in items:
            if r.status != "completed" or r.context_length_chunks != target_len:
                continue
            if strategy is not None and r.strategy != strategy:
                continue
            out[(r.case_id, r.requested_position)] = r
        return out

    idx_short = _index(results_baseline, short_length)
    idx_hard = _index(results_baseline, long_length)
    idx_neut = _index(results_neutral, long_length)

    common_long = sorted(set(idx_hard.keys()) & set(idx_neut.keys()), key=lambda k: (k[0], -1 if k[1] is None else k[1]))
    common_all = sorted(set(idx_short.keys()) & set(common_long), key=lambda k: (k[0], -1 if k[1] is None else k[1]))

    gold_id_matches = 0
    hard_subset_exact_matches = 0
    pos_diffs_long: List[float] = []
    span_diffs_long: List[float] = []
    pos_diffs_short_vs_neut: List[float] = []
    span_diffs_short_vs_neut: List[float] = []

    for key in common_long:
        rh = idx_hard[key]
        rn = idx_neut[key]
        if set(rh.gold_evidence_ids) == set(rn.gold_evidence_ids):
            gold_id_matches += 1
        if rh.actual_position is not None and rn.actual_position is not None:
            pos_diffs_long.append(abs(rh.actual_position - rn.actual_position))
        if rh.evidence_span is not None and rn.evidence_span is not None:
            span_diffs_long.append(abs(rh.evidence_span - rn.evidence_span))

    for key in common_all:
        rs = idx_short[key]
        rn = idx_neut[key]
        short_hard_dists = set(rs.context_chunk_ids) - set(rs.gold_evidence_ids)
        neut_non_filler_dists = {
            cid for cid in rn.context_chunk_ids
            if cid not in set(rn.gold_evidence_ids) and not cid.startswith("filler_")
        }
        if short_hard_dists == neut_non_filler_dists:
            hard_subset_exact_matches += 1
        if rs.actual_position is not None and rn.actual_position is not None:
            pos_diffs_short_vs_neut.append(abs(rs.actual_position - rn.actual_position))
        if rs.evidence_span is not None and rn.evidence_span is not None:
            span_diffs_short_vs_neut.append(abs(rs.evidence_span - rn.evidence_span))

    return {
        "matched_long_conditions": len(common_long),
        "matched_all_three_conditions": len(common_all),
        "gold_evidence_identity_match_rate": round(gold_id_matches / len(common_long), 6) if common_long else None,
        "hard_distractor_identity_match_rate": round(hard_subset_exact_matches / len(common_all), 6) if common_all else None,
        "mean_abs_actual_position_diff_long": round(sum(pos_diffs_long) / len(pos_diffs_long), 6) if pos_diffs_long else None,
        "max_abs_actual_position_diff_long": round(max(pos_diffs_long), 6) if pos_diffs_long else None,
        "mean_abs_evidence_span_diff_long": round(sum(span_diffs_long) / len(span_diffs_long), 6) if span_diffs_long else None,
        "mean_abs_actual_position_diff_short_vs_neutral": round(sum(pos_diffs_short_vs_neut) / len(pos_diffs_short_vs_neut), 6) if pos_diffs_short_vs_neut else None,
        "max_abs_actual_position_diff_short_vs_neutral": round(max(pos_diffs_short_vs_neut), 6) if pos_diffs_short_vs_neut else None,
        "mean_abs_evidence_span_diff_short_vs_neutral": round(sum(span_diffs_short_vs_neut) / len(span_diffs_short_vs_neut), 6) if span_diffs_short_vs_neut else None,
        "prompt_tokens_distribution": {
            f"{short_length}_chunks": summarize_token_distribution([r.prompt_tokens for r in idx_short.values()]),
            f"{long_length}_chunks_neutral_filler": summarize_token_distribution([r.prompt_tokens for r in idx_neut.values()]),
            f"{long_length}_chunks_hard_negative": summarize_token_distribution([r.prompt_tokens for r in idx_hard.values()]),
        },
        "context_tokens_distribution": {
            f"{short_length}_chunks": summarize_token_distribution([r.context_tokens for r in idx_short.values()]),
            f"{long_length}_chunks_neutral_filler": summarize_token_distribution([r.context_tokens for r in idx_neut.values()]),
            f"{long_length}_chunks_hard_negative": summarize_token_distribution([r.context_tokens for r in idx_hard.values()]),
        },
    }


def model_x_ablation_interaction_comparison(
    base_model_a: Sequence[TestCaseResult],
    neut_model_a: Sequence[TestCaseResult],
    base_model_b: Sequence[TestCaseResult],
    neut_model_b: Sequence[TestCaseResult],
    *,
    short_length: int = 10,
    long_length: int = 40,
    label_a: str = "Model A",
    label_b: str = "Model B",
    strategy: Optional[str] = None,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Direct Model x Manipulation interaction test for the Context-Length vs. Topical-Competition ablation.

    Tests whether Model B and Model A respond differently to:
      1. Neutral-context expansion:  D_len_i  = (B_40_neut - B_10) - (A_40_neut - A_10)
      2. Topical competition:        D_comp_i = (B_40_hard - B_40_neut) - (A_40_hard - A_40_neut)
    over the identical paired QA cases, with 95% percentile bootstrap CIs (B=10,000),
    two-sided sign-flip permutation p-values (R=10,000), and Holm-Bonferroni adjustment
    across both the 8-test within-model family and the 4-test cross-model interaction family.
    """
    def _case_means(items: Sequence[TestCaseResult], target_len: int) -> Dict[str, Tuple[float, float]]:
        by_case: Dict[str, List[TestCaseResult]] = defaultdict(list)
        for r in items:
            if r.status != "completed" or r.context_length_chunks != target_len:
                continue
            if strategy is not None and r.strategy != strategy:
                continue
            by_case[r.case_id].append(r)
        return {
            cid: (
                sum(x.answer_exact_match for x in rs) / len(rs),
                sum(x.answer_f1 for x in rs) / len(rs),
            )
            for cid, rs in by_case.items()
        }

    a_short = _case_means(base_model_a, short_length)
    a_hard = _case_means(base_model_a, long_length)
    a_neut = _case_means(neut_model_a, long_length)

    b_short = _case_means(base_model_b, short_length)
    b_hard = _case_means(base_model_b, long_length)
    b_neut = _case_means(neut_model_b, long_length)

    common = sorted(
        set(a_short) & set(a_hard) & set(a_neut) & set(b_short) & set(b_hard) & set(b_neut)
    )
    n_cases = len(common)
    if n_cases == 0:
        return {"n_cases": 0, "warning": "No overlapping cases across all 6 conditions."}

    def _stats(diffs: List[float]) -> Dict[str, Any]:
        return {
            "mean_diff": round(sum(diffs) / n_cases, 6),
            "ci95": bootstrap_mean_ci(diffs, seed=seed, min_samples=min_ci_samples),
            "p_value": paired_permutation_p_value(diffs, seed=seed),
        }

    # Within-model treatment effects
    a_len_em = [a_neut[c][0] - a_short[c][0] for c in common]
    a_len_f1 = [a_neut[c][1] - a_short[c][1] for c in common]
    a_comp_em = [a_hard[c][0] - a_neut[c][0] for c in common]
    a_comp_f1 = [a_hard[c][1] - a_neut[c][1] for c in common]

    b_len_em = [b_neut[c][0] - b_short[c][0] for c in common]
    b_len_f1 = [b_neut[c][1] - b_short[c][1] for c in common]
    b_comp_em = [b_hard[c][0] - b_neut[c][0] for c in common]
    b_comp_f1 = [b_hard[c][1] - b_neut[c][1] for c in common]

    within_list = [
        ("a_length_em", f"{label_a} | 10->40 neutral | EM", _stats(a_len_em)),
        ("a_length_f1", f"{label_a} | 10->40 neutral | F1", _stats(a_len_f1)),
        ("a_comp_em", f"{label_a} | 40 neutral->hard | EM", _stats(a_comp_em)),
        ("a_comp_f1", f"{label_a} | 40 neutral->hard | F1", _stats(a_comp_f1)),
        ("b_length_em", f"{label_b} | 10->40 neutral | EM", _stats(b_len_em)),
        ("b_length_f1", f"{label_b} | 10->40 neutral | F1", _stats(b_len_f1)),
        ("b_comp_em", f"{label_b} | 40 neutral->hard | EM", _stats(b_comp_em)),
        ("b_comp_f1", f"{label_b} | 40 neutral->hard | F1", _stats(b_comp_f1)),
    ]
    within_holm = holm_bonferroni([row[2]["p_value"] for row in within_list])
    within_family = {
        key: {"label": lbl, **st, "p_holm_8": ph}
        for (key, lbl, st), ph in zip(within_list, within_holm)
    }

    # Direct cross-model interaction tests (Model B minus Model A)
    d_len_em = [b - a for a, b in zip(a_len_em, b_len_em)]
    d_len_f1 = [b - a for a, b in zip(a_len_f1, b_len_f1)]
    d_comp_em = [b - a for a, b in zip(a_comp_em, b_comp_em)]
    d_comp_f1 = [b - a for a, b in zip(a_comp_f1, b_comp_f1)]

    inter_list = [
        ("neutral_context_interaction_em", f"({label_b} - {label_a}) Neutral-Context Effect | EM", _stats(d_len_em)),
        ("neutral_context_interaction_f1", f"({label_b} - {label_a}) Neutral-Context Effect | F1", _stats(d_len_f1)),
        ("topical_competition_interaction_em", f"({label_b} - {label_a}) Topical-Competition Effect | EM", _stats(d_comp_em)),
        ("topical_competition_interaction_f1", f"({label_b} - {label_a}) Topical-Competition Effect | F1", _stats(d_comp_f1)),
    ]
    inter_holm = holm_bonferroni([row[2]["p_value"] for row in inter_list])
    interaction_family = {
        key: {"label": lbl, **st, "p_holm_4": ph}
        for (key, lbl, st), ph in zip(inter_list, inter_holm)
    }

    return {
        "label_a": label_a,
        "label_b": label_b,
        "short_length": short_length,
        "long_length": long_length,
        "n_cases": n_cases,
        "bootstrap_iterations": 10000,
        "permutation_iterations": 10000,
        "within_model_family_8_tests": within_family,
        "cross_model_interaction_family_4_tests": interaction_family,
    }


def position_standardized_ablation_interaction(
    base_model_a: Sequence[TestCaseResult],
    neut_model_a: Sequence[TestCaseResult],
    base_model_b: Sequence[TestCaseResult],
    neut_model_b: Sequence[TestCaseResult],
    *,
    short_length: int = 10,
    long_length: int = 40,
    label_a: str = "Model A",
    label_b: str = "Model B",
    max_actual_pos_diff: float = 0.03,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Position-standardized neutral-expansion interaction analysis.

    Tests whether the cross-model neutral-expansion interaction (Model B - Model A)
    persists after eliminating 10-vs-40 edge-geometry shifts, via three controls:
      1. Interior bins only (requested_position in {25, 50, 75})
      2. Strictly position-matched pairs (|actual_pos_40_neut - actual_pos_10| <= max_actual_pos_diff)
      3. Per-requested-bin stratified interaction (0%, 25%, 50%, 75%, 100%)
    """
    def _index(items: Sequence[TestCaseResult], target_len: int) -> Dict[Tuple[str, Optional[int]], TestCaseResult]:
        return {
            (r.case_id, r.requested_position): r
            for r in items
            if r.status == "completed" and r.context_length_chunks == target_len
        }

    a_s = _index(base_model_a, short_length)
    a_n = _index(neut_model_a, long_length)
    b_s = _index(base_model_b, short_length)
    b_n = _index(neut_model_b, long_length)
    common_keys = sorted(
        set(a_s) & set(a_n) & set(b_s) & set(b_n),
        key=lambda k: (k[0], -1 if k[1] is None else k[1]),
    )

    def _eval_subset(keys: List[Tuple[str, Optional[int]]]) -> Dict[str, Any]:
        by_case_a_s: Dict[str, List[TestCaseResult]] = defaultdict(list)
        by_case_a_n: Dict[str, List[TestCaseResult]] = defaultdict(list)
        by_case_b_s: Dict[str, List[TestCaseResult]] = defaultdict(list)
        by_case_b_n: Dict[str, List[TestCaseResult]] = defaultdict(list)
        pos_diffs: List[float] = []
        for k in keys:
            cid = k[0]
            by_case_a_s[cid].append(a_s[k])
            by_case_a_n[cid].append(a_n[k])
            by_case_b_s[cid].append(b_s[k])
            by_case_b_n[cid].append(b_n[k])
            pos_s = a_s[k].actual_position
            pos_n = a_n[k].actual_position
            if pos_s is not None and pos_n is not None:
                pos_diffs.append(abs(pos_n - pos_s))

        cids = sorted(by_case_a_s.keys())
        n_cases = len(cids)
        if n_cases == 0:
            return {"n_cases": 0, "n_conditions": 0}

        da_em = [sum(x.answer_exact_match for x in by_case_a_n[c]) / len(by_case_a_n[c]) - sum(x.answer_exact_match for x in by_case_a_s[c]) / len(by_case_a_s[c]) for c in cids]
        db_em = [sum(x.answer_exact_match for x in by_case_b_n[c]) / len(by_case_b_n[c]) - sum(x.answer_exact_match for x in by_case_b_s[c]) / len(by_case_b_s[c]) for c in cids]
        did_em = [b - a for a, b in zip(da_em, db_em)]

        da_f1 = [sum(x.answer_f1 for x in by_case_a_n[c]) / len(by_case_a_n[c]) - sum(x.answer_f1 for x in by_case_a_s[c]) / len(by_case_a_s[c]) for c in cids]
        db_f1 = [sum(x.answer_f1 for x in by_case_b_n[c]) / len(by_case_b_n[c]) - sum(x.answer_f1 for x in by_case_b_s[c]) / len(by_case_b_s[c]) for c in cids]
        did_f1 = [b - a for a, b in zip(da_f1, db_f1)]

        return {
            "n_cases": n_cases,
            "n_conditions": len(keys),
            "mean_abs_pos_diff": round(sum(pos_diffs) / len(pos_diffs), 6) if pos_diffs else None,
            "delta_a_em": round(sum(da_em) / n_cases, 6),
            "delta_b_em": round(sum(db_em) / n_cases, 6),
            "did_em_b_minus_a": round(sum(did_em) / n_cases, 6),
            "did_em_ci95": bootstrap_mean_ci(did_em, seed=seed, min_samples=min_ci_samples),
            "did_em_p_value": paired_permutation_p_value(did_em, seed=seed),
            "delta_a_f1": round(sum(da_f1) / n_cases, 6),
            "delta_b_f1": round(sum(db_f1) / n_cases, 6),
            "did_f1_b_minus_a": round(sum(did_f1) / n_cases, 6),
            "did_f1_ci95": bootstrap_mean_ci(did_f1, seed=seed, min_samples=min_ci_samples),
            "did_f1_p_value": paired_permutation_p_value(did_f1, seed=seed),
        }

    interior_keys = [k for k in common_keys if k[1] in (25, 50, 75)]
    strict_keys: List[Tuple[str, Optional[int]]] = []
    for k in common_keys:
        p_s = a_s[k].actual_position
        p_n = a_n[k].actual_position
        if p_s is not None and p_n is not None and abs(p_n - p_s) <= max_actual_pos_diff:
            strict_keys.append(k)
    by_bin = {}
    for b in (0, 25, 50, 75, 100):
        b_keys = [k for k in common_keys if k[1] == b]
        if b_keys:
            by_bin[str(b)] = _eval_subset(b_keys)

    return {
        "label_a": label_a,
        "label_b": label_b,
        "short_length": short_length,
        "long_length": long_length,
        "max_actual_pos_diff": max_actual_pos_diff,
        "interior_bins_25_50_75": _eval_subset(interior_keys),
        "strict_position_matched": _eval_subset(strict_keys),
        "by_requested_bin": by_bin,
    }


def compute_ceiling_normalized_metrics(
    target_results: Sequence[TestCaseResult],
    closed_book_results: Sequence[TestCaseResult],
    gold_only_results: Sequence[TestCaseResult],
    *,
    target_context_length: Optional[int] = None,
    target_strategy: Optional[str] = None,
    n_bootstrap: int = 10000,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Compute ceiling-normalized accuracy over paired QA cases:

        Normalized Score = (Score_target - Score_closed_book) / (Score_gold_only - Score_closed_book)

    Aggregates observations to one mean EM/F1 per case_id before pairing so repeated
    position bins never inflate sample size, and computes case-clustered 95% percentile
    bootstrap confidence intervals (B=10,000 by default).
    """

    def _case_means(
        items: Sequence[TestCaseResult],
        *,
        ctx_len: Optional[int] = None,
        strat: Optional[str] = None,
    ) -> Dict[str, Tuple[float, float]]:
        by_case: Dict[str, List[TestCaseResult]] = defaultdict(list)
        for r in items:
            if r.status != "completed":
                continue
            if ctx_len is not None and r.context_length_chunks != ctx_len:
                continue
            if strat is not None and r.strategy != strat:
                continue
            by_case[r.case_id].append(r)
        return {
            cid: (
                sum(x.answer_exact_match for x in rs) / len(rs),
                sum(x.answer_f1 for x in rs) / len(rs),
            )
            for cid, rs in by_case.items()
        }

    t_map = _case_means(target_results, ctx_len=target_context_length, strat=target_strategy)
    cb_map = _case_means(closed_book_results)
    go_map = _case_means(gold_only_results)

    common = sorted(set(t_map) & set(cb_map) & set(go_map))
    n_cases = len(common)
    if n_cases == 0:
        return {
            "n_cases": 0,
            "target_context_length": target_context_length,
            "target_strategy": target_strategy,
            "warning": "No overlapping completed cases across target, closed_book, and gold_only.",
        }

    def _ratio_bootstrap_ci(
        t_vals: List[float],
        cb_vals: List[float],
        go_vals: List[float],
        *,
        rng_seed: int,
    ) -> Optional[Tuple[float, float]]:
        if len(t_vals) < min_ci_samples:
            return None
        rng = random.Random(rng_seed)
        n = len(t_vals)
        boot_ratios: List[float] = []
        for _ in range(n_bootstrap):
            idxs = [rng.randrange(n) for _ in range(n)]
            m_t = sum(t_vals[i] for i in idxs) / n
            m_cb = sum(cb_vals[i] for i in idxs) / n
            m_go = sum(go_vals[i] for i in idxs) / n
            denom = m_go - m_cb
            if abs(denom) > 1e-9:
                boot_ratios.append((m_t - m_cb) / denom)
        if len(boot_ratios) < max(100, n_bootstrap // 10):
            return None
        boot_ratios.sort()
        lo_idx = int(0.025 * (len(boot_ratios) - 1))
        hi_idx = int(0.975 * (len(boot_ratios) - 1))
        return (round(boot_ratios[lo_idx], 6), round(boot_ratios[hi_idx], 6))

    def _summarize_metric(idx: int, metric_seed: int) -> Dict[str, Any]:
        t_vals = [t_map[c][idx] for c in common]
        cb_vals = [cb_map[c][idx] for c in common]
        go_vals = [go_map[c][idx] for c in common]
        mean_t = sum(t_vals) / n_cases
        mean_cb = sum(cb_vals) / n_cases
        mean_go = sum(go_vals) / n_cases
        headroom = mean_go - mean_cb
        gain = mean_t - mean_cb
        loss = mean_t - mean_go
        norm_score = round(gain / headroom, 6) if abs(headroom) > 1e-9 else None
        return {
            "closed_book_mean": round(mean_cb, 6),
            "closed_book_ci95": bootstrap_mean_ci(cb_vals, seed=metric_seed, min_samples=min_ci_samples),
            "gold_only_mean": round(mean_go, 6),
            "gold_only_ci95": bootstrap_mean_ci(go_vals, seed=metric_seed + 1, min_samples=min_ci_samples),
            "target_mean": round(mean_t, 6),
            "target_ci95": bootstrap_mean_ci(t_vals, seed=metric_seed + 2, min_samples=min_ci_samples),
            "oracle_headroom": round(headroom, 6),
            "context_gain": round(gain, 6),
            "context_gain_ci95": bootstrap_mean_ci(
                [t - cb for t, cb in zip(t_vals, cb_vals)],
                seed=metric_seed + 3,
                min_samples=min_ci_samples,
            ),
            "distractor_loss": round(loss, 6),
            "distractor_loss_ci95": bootstrap_mean_ci(
                [t - go for t, go in zip(t_vals, go_vals)],
                seed=metric_seed + 4,
                min_samples=min_ci_samples,
            ),
            "ceiling_normalized": norm_score,
            "ceiling_normalized_ci95": _ratio_bootstrap_ci(
                t_vals, cb_vals, go_vals, rng_seed=metric_seed + 5
            ),
        }

    return {
        "n_cases": n_cases,
        "target_context_length": target_context_length,
        "target_strategy": target_strategy,
        "bootstrap_iterations": n_bootstrap,
        "em": _summarize_metric(0, seed),
        "f1": _summarize_metric(1, seed + 100),
    }


def paired_cross_model_ceiling_comparison(
    *,
    conditions_a: Dict[str, Sequence[TestCaseResult]],
    closed_book_a: Sequence[TestCaseResult],
    gold_only_a: Sequence[TestCaseResult],
    conditions_b: Dict[str, Sequence[TestCaseResult]],
    closed_book_b: Sequence[TestCaseResult],
    gold_only_b: Sequence[TestCaseResult],
    label_a: str = "Model A",
    label_b: str = "Model B",
    n_bootstrap: int = 10000,
    n_permutations: int = 10000,
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Direct paired cross-model inference (Model B - Model A) across conditions on both
    raw scores and ceiling-normalized scores using joint case-clustered resampling.

    Avoids informal CI-overlap comparisons by resampling the exact same case_id indices
    across both models simultaneously on each bootstrap draw (B=10,000) and applying
    Holm-Bonferroni correction across the family of conditions.
    """

    def _case_means(items: Sequence[TestCaseResult]) -> Dict[str, Tuple[float, float]]:
        by_case: Dict[str, List[TestCaseResult]] = defaultdict(list)
        for r in items:
            if r.status == "completed":
                by_case[r.case_id].append(r)
        return {
            cid: (
                sum(x.answer_exact_match for x in rs) / len(rs),
                sum(x.answer_f1 for x in rs) / len(rs),
            )
            for cid, rs in by_case.items()
        }

    cb_a = _case_means(closed_book_a)
    go_a = _case_means(gold_only_a)
    cb_b = _case_means(closed_book_b)
    go_b = _case_means(gold_only_b)

    shared_conds = [k for k in conditions_a.keys() if k in conditions_b]
    raw_entries: List[Tuple[str, str, Dict[str, Any]]] = []
    norm_entries: List[Tuple[str, str, Dict[str, Any]]] = []
    out_conditions: Dict[str, Dict[str, Any]] = {}

    for c_idx, cname in enumerate(shared_conds):
        ma = _case_means(conditions_a[cname])
        mb = _case_means(conditions_b[cname])
        common = sorted(set(ma) & set(mb) & set(cb_a) & set(go_a) & set(cb_b) & set(go_b))
        n = len(common)
        if n == 0:
            out_conditions[cname] = {"n_cases": 0, "warning": "No overlapping cases."}
            continue

        cond_block: Dict[str, Any] = {"n_cases": n}
        for m_idx, m_name in ((0, "em"), (1, "f1")):
            ta = [ma[c][m_idx] for c in common]
            tb = [mb[c][m_idx] for c in common]
            cba = [cb_a[c][m_idx] for c in common]
            goa = [go_a[c][m_idx] for c in common]
            cbb = [cb_b[c][m_idx] for c in common]
            gob = [go_b[c][m_idx] for c in common]

            raw_diffs = [b - a for a, b in zip(ta, tb)]
            mean_raw_diff = round(sum(raw_diffs) / n, 6)
            raw_ci95 = bootstrap_mean_ci(
                raw_diffs, n_bootstrap=n_bootstrap, seed=seed + c_idx * 10 + m_idx, min_samples=min_ci_samples
            )
            raw_p = paired_permutation_p_value(
                raw_diffs, n_permutations=n_permutations, seed=seed + c_idx * 10 + m_idx
            )

            # Ratio-of-means ceiling-normalized point estimates
            ha = (sum(goa) - sum(cba)) / n
            hb = (sum(gob) - sum(cbb)) / n
            na = ((sum(ta) - sum(cba)) / n) / ha if abs(ha) > 1e-9 else None
            nb = ((sum(tb) - sum(cbb)) / n) / hb if abs(hb) > 1e-9 else None
            diff_norm = round(nb - na, 6) if (na is not None and nb is not None) else None

            # Joint paired case-clustered bootstrap for (N_B - N_A)
            rng = random.Random(seed + 1000 + c_idx * 10 + m_idx)
            boot_diffs: List[float] = []
            degenerate = 0
            for _ in range(n_bootstrap):
                idxs = [rng.randrange(n) for _ in range(n)]
                m_ta = sum(ta[i] for i in idxs) / n
                m_cba = sum(cba[i] for i in idxs) / n
                m_goa = sum(goa[i] for i in idxs) / n
                m_tb = sum(tb[i] for i in idxs) / n
                m_cbb = sum(cbb[i] for i in idxs) / n
                m_gob = sum(gob[i] for i in idxs) / n
                da_d = m_goa - m_cba
                db_d = m_gob - m_cbb
                if abs(da_d) <= 1e-9 or abs(db_d) <= 1e-9:
                    degenerate += 1
                    continue
                boot_diffs.append(((m_tb - m_cbb) / db_d) - ((m_ta - m_cba) / da_d))

            norm_ci95: Optional[Tuple[float, float]] = None
            norm_p: float = 1.0
            if n >= min_ci_samples and len(boot_diffs) >= max(100, n_bootstrap // 10):
                boot_diffs.sort()
                lo_i = int(0.025 * (len(boot_diffs) - 1))
                hi_i = int(0.975 * (len(boot_diffs) - 1))
                norm_ci95 = (round(boot_diffs[lo_i], 6), round(boot_diffs[hi_i], 6))
                # Two-sided bootstrap p-value: 2 * min(P(D* <= 0), P(D* >= 0))
                p_le = (sum(1 for x in boot_diffs if x <= 0.0) + 1.0) / (len(boot_diffs) + 1.0)
                p_ge = (sum(1 for x in boot_diffs if x >= 0.0) + 1.0) / (len(boot_diffs) + 1.0)
                norm_p = round(min(1.0, 2.0 * min(p_le, p_ge)), 6)

            metric_dict = {
                "raw_mean_a": round(sum(ta) / n, 6),
                "raw_mean_b": round(sum(tb) / n, 6),
                "raw_diff_b_minus_a": mean_raw_diff,
                "raw_diff_ci95": raw_ci95,
                "raw_diff_p_value": raw_p,
                "norm_a": round(na, 6) if na is not None else None,
                "norm_b": round(nb, 6) if nb is not None else None,
                "norm_diff_b_minus_a": diff_norm,
                "norm_diff_ci95": norm_ci95,
                "norm_diff_p_value": norm_p,
                "degenerate_bootstrap_draws": degenerate,
            }
            cond_block[m_name] = metric_dict
            raw_entries.append((cname, m_name, metric_dict))
            norm_entries.append((cname, m_name, metric_dict))
        out_conditions[cname] = cond_block

    raw_holm = holm_bonferroni([e[2]["raw_diff_p_value"] for e in raw_entries])
    for (_, _, d), ph in zip(raw_entries, raw_holm):
        d[f"raw_diff_p_holm_{len(raw_entries)}"] = ph

    norm_holm = holm_bonferroni([e[2]["norm_diff_p_value"] for e in norm_entries])
    for (_, _, d), ph in zip(norm_entries, norm_holm):
        d[f"norm_diff_p_holm_{len(norm_entries)}"] = ph

    return {
        "label_a": label_a,
        "label_b": label_b,
        "formula": "N_{m,c} = (mean(Y_{m,c}) - mean(Y_{m,closed_book})) / (mean(Y_{m,gold_only}) - mean(Y_{m,closed_book}))",
        "bootstrap_procedure": f"Joint case-clustered percentile bootstrap (B={n_bootstrap}, seed={seed}) resampling identical case_id indices across both models simultaneously.",
        "conditions": out_conditions,
    }


def summarize_throughput_distribution(results: Sequence[TestCaseResult]) -> Dict[str, Any]:
    """Summarize full percentile distributions (P10/P25/P50/P75/P90/P95) for prefill tok/s,
    decode tok/s, and wall-clock latency_ms across completed observations."""

    def _dist(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0}
        s = sorted(vals)
        n = len(s)

        def _pct(p: float) -> float:
            idx = (n - 1) * p
            lo = int(idx)
            hi = min(n - 1, lo + 1)
            frac = idx - lo
            return round(s[lo] + frac * (s[hi] - s[lo]), 2)

        return {
            "n": n,
            "min": round(s[0], 2),
            "p10": _pct(0.10),
            "p25": _pct(0.25),
            "median": _pct(0.50),
            "mean": round(sum(s) / n, 2),
            "p75": _pct(0.75),
            "p90": _pct(0.90),
            "p95": _pct(0.95),
            "max": round(s[-1], 2),
        }

    completed = [r for r in results if r.status == "completed"]
    prefill: List[float] = []
    decode: List[float] = []
    latency: List[float] = []
    for r in completed:
        if r.latency_ms is not None:
            latency.append(float(r.latency_ms))
        pmeta = (r.metadata or {}).get("provider_meta") or {}
        pf = pmeta.get("prefill_tok_per_sec")
        dc = pmeta.get("decode_tok_per_sec")
        if isinstance(pf, (int, float)):
            prefill.append(float(pf))
        if isinstance(dc, (int, float)):
            decode.append(float(dc))

    return {
        "n_completed": len(completed),
        "prefill_tok_per_sec": _dist(prefill),
        "decode_tok_per_sec": _dist(decode),
        "latency_ms": _dist(latency),
    }
