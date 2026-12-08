"""Paired statistical testing, clustered bootstrap CIs, and Holm-Bonferroni correction."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from positionscope.schemas import TestCaseResult

MIN_CI_SAMPLE_SIZE = 10


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
    min_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Optional[Tuple[float, float]]:
    """Compute a deterministic percentile bootstrap confidence interval for the mean.

    Suppresses degenerate CIs by returning None when `len(values) < min_samples`.
    """
    n = len(values)
    if n < max(1, min_samples):
        return None
    if n == 1:
        v = round(float(values[0]), 6)
        return (v, v)

    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_bootstrap):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        means.append(sample_sum / n)

    means.sort()
    alpha = 1.0 - confidence
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_bootstrap)))
    hi_idx = min(n_bootstrap - 1, int(math.ceil((1.0 - alpha / 2.0) * n_bootstrap)) - 1)
    return (round(means[lo_idx], 6), round(means[hi_idx], 6))


def clustered_bootstrap_mean_ci(
    results: Sequence[TestCaseResult],
    *,
    metric: str = "answer_exact_match",
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
    min_clusters: int = MIN_CI_SAMPLE_SIZE,
) -> Optional[Tuple[float, float]]:
    """Case-level clustered bootstrap CI (resamples cases rather than correlated condition rows)."""
    by_case: Dict[str, List[float]] = {}
    for r in results:
        if r.status == "completed":
            val = float(getattr(r, metric))
            by_case.setdefault(r.case_id, []).append(val)

    case_means = [sum(vals) / len(vals) for vals in by_case.values()]
    return bootstrap_mean_ci(
        case_means,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        seed=seed,
        min_samples=min_clusters,
    )


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down multiple-comparison adjustment to p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def mcnemar_exact_p_value(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (b, c) via binomial sum."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_permutation_p_value(
    diffs: Sequence[float],
    *,
    n_permutations: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided Monte Carlo paired sign-flip permutation test on per-case differences."""
    n = len(diffs)
    if n == 0:
        return 1.0
    observed = abs(sum(diffs) / n)
    if observed == 0.0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        perm_sum = 0.0
        for d in diffs:
            perm_sum += d if rng.random() < 0.5 else -d
        if abs(perm_sum / n) >= observed - 1e-12:
            extreme += 1
    return round((extreme + 1.0) / (n_permutations + 1.0), 6)


def paired_condition_comparison(
    group_a: Sequence[TestCaseResult],
    group_b: Sequence[TestCaseResult],
    *,
    label_a: str = "Condition A",
    label_b: str = "Condition B",
    seed: int = 42,
    min_ci_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Compare two sets of results paired by (case_id, context_length_chunks, requested_position).

    Suppresses bootstrap CIs when `n_paired < min_ci_samples` to avoid degenerate intervals.
    """
    by_case_a: Dict[Tuple[str, int], List[TestCaseResult]] = {}
    by_case_b: Dict[Tuple[str, int], List[TestCaseResult]] = {}
    for r in group_a:
        if r.status == "completed":
            by_case_a.setdefault((r.case_id, r.context_length_chunks), []).append(r)
    for r in group_b:
        if r.status == "completed":
            by_case_b.setdefault((r.case_id, r.context_length_chunks), []).append(r)

    pair_keys = sorted(set(by_case_a.keys()) & set(by_case_b.keys()))
    single_obs_per_case = bool(pair_keys) and all(
        len(by_case_a[k]) == 1 and len(by_case_b[k]) == 1 for k in pair_keys
    )

    if single_obs_per_case:
        # Exactly one completed observation per (case_id, context_length) in both conditions:
        # cases are independent binary trials, so exact McNemar is valid without double-counting.
        exact_positions_match = all(
            by_case_a[k][0].requested_position == by_case_b[k][0].requested_position
            for k in pair_keys
        )
        pairing_mode = "exact_condition" if exact_positions_match else "case_level_single"
        em_a = [by_case_a[k][0].answer_exact_match for k in pair_keys]
        em_b = [by_case_b[k][0].answer_exact_match for k in pair_keys]
        f1_a = [by_case_a[k][0].answer_f1 for k in pair_keys]
        f1_b = [by_case_b[k][0].answer_f1 for k in pair_keys]
        n_paired = len(pair_keys)
        em_diffs = [b - a for a, b in zip(em_a, em_b)]
        f1_diffs = [b - a for a, b in zip(f1_a, f1_b)]
        b_only = sum(1 for a, b in zip(em_a, em_b) if a < 0.5 and b >= 0.5)
        a_only = sum(1 for a, b in zip(em_a, em_b) if a >= 0.5 and b < 0.5)
        em_p = mcnemar_exact_p_value(b_only, a_only)
        f1_p = paired_permutation_p_value(f1_diffs, seed=seed)
        test_name_em = "mcnemar_exact"
    else:
        # Multiple observations per case in at least one condition: aggregate to case-level
        # means so each unique (case_id, context_length) contributes at most one paired unit.
        pairing_mode = "case_mean_by_context_length"
        em_a = [sum(x.answer_exact_match for x in by_case_a[k]) / len(by_case_a[k]) for k in pair_keys]
        em_b = [sum(x.answer_exact_match for x in by_case_b[k]) / len(by_case_b[k]) for k in pair_keys]
        f1_a = [sum(x.answer_f1 for x in by_case_a[k]) / len(by_case_a[k]) for k in pair_keys]
        f1_b = [sum(x.answer_f1 for x in by_case_b[k]) / len(by_case_b[k]) for k in pair_keys]
        n_paired = len(pair_keys)
        em_diffs = [b - a for a, b in zip(em_a, em_b)]
        f1_diffs = [b - a for a, b in zip(f1_a, f1_b)]
        em_p = paired_permutation_p_value(em_diffs, seed=seed)
        f1_p = paired_permutation_p_value(f1_diffs, seed=seed)
        test_name_em = "paired_permutation"

    if n_paired == 0:
        return {
            "label_a": label_a,
            "label_b": label_b,
            "n_paired": 0,
            "pairing_mode": pairing_mode,
            "warning": "No overlapping completed cases found between the two selected conditions.",
        }

    mean_em_a = round(sum(em_a) / n_paired, 6)
    mean_em_b = round(sum(em_b) / n_paired, 6)
    mean_f1_a = round(sum(f1_a) / n_paired, 6)
    mean_f1_b = round(sum(f1_b) / n_paired, 6)

    ci_suppressed = n_paired < min_ci_samples
    warning = (
        f"Small paired sample (n={n_paired} < {min_ci_samples}). Bootstrap CIs are suppressed to avoid degenerate intervals."
        if ci_suppressed
        else None
    )

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_paired": n_paired,
        "pairing_mode": pairing_mode,
        "ci_suppressed": ci_suppressed,
        "mean_em_a": mean_em_a,
        "mean_em_b": mean_em_b,
        "delta_em_b_minus_a": round(mean_em_b - mean_em_a, 6),
        "delta_em_ci95": bootstrap_mean_ci(em_diffs, seed=seed, min_samples=min_ci_samples),
        "em_test": test_name_em,
        "em_p_value": em_p,
        "mean_f1_a": mean_f1_a,
        "mean_f1_b": mean_f1_b,
        "delta_f1_b_minus_a": round(mean_f1_b - mean_f1_a, 6),
        "delta_f1_ci95": bootstrap_mean_ci(f1_diffs, seed=seed, min_samples=min_ci_samples),
        "f1_test": "paired_permutation",
        "f1_p_value": f1_p,
        "warning": warning,
    }


def tost_paired_equivalence(
    diffs: Sequence[float],
    *,
    margin: float = 0.05,
    alpha: float = 0.05,
    n_bootstrap: int = 10000,
    n_permutations: int = 10000,
    seed: int = 42,
    min_samples: int = MIN_CI_SAMPLE_SIZE,
) -> Dict[str, Any]:
    """Two One-Sided Tests (TOST) for paired practical equivalence within [-margin, +margin].

    Tests:
      H01: mu <= -margin  vs  H11: mu > -margin   (lower bound, one-sided p_lower)
      H02: mu >= +margin  vs  H12: mu < +margin   (upper bound, one-sided p_upper)
    Equivalence is established at level alpha iff p_tost = max(p_lower, p_upper) < alpha,
    which aligns with the (1 - 2*alpha) [90% for alpha=0.05] bootstrap CI lying strictly
    inside (-margin, +margin).

    Separately reports the standard two-sided superiority/difference permutation p-value
    (`p_two_sided_diff`) and 95% CI so equivalence and difference p-values are never conflated.
    """
    n = len(diffs)
    if n == 0:
        return {"n": 0, "margin": margin, "alpha": alpha, "warning": "No paired differences provided."}

    mean_diff = sum(diffs) / n
    ci90 = bootstrap_mean_ci(
        diffs,
        confidence=1.0 - 2.0 * alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        min_samples=min_samples,
    )
    ci95 = bootstrap_mean_ci(
        diffs,
        confidence=0.95,
        n_bootstrap=n_bootstrap,
        seed=seed,
        min_samples=min_samples,
    )

    # Bootstrap one-sided TOST p-values (exact dual of percentile bootstrap 90% CI)
    rng = random.Random(seed)
    boot_le_neg = 0
    boot_ge_pos = 0
    for _ in range(n_bootstrap):
        bmean = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        if bmean <= -margin:
            boot_le_neg += 1
        if bmean >= margin:
            boot_ge_pos += 1
    p_lower_boot = round((boot_le_neg + 1.0) / (n_bootstrap + 1.0), 6)
    p_upper_boot = round((boot_ge_pos + 1.0) / (n_bootstrap + 1.0), 6)
    p_tost_boot = round(max(p_lower_boot, p_upper_boot), 6)

    # One-sided paired sign-flip permutation p-values on boundary-shifted differences
    rng_p = random.Random(seed + 17)
    shifted_lo = [d + margin for d in diffs]  # under H01: mean(d + margin) <= 0
    obs_lo = sum(shifted_lo) / n
    ext_lo = 0
    shifted_hi = [d - margin for d in diffs]  # under H02: mean(d - margin) >= 0
    obs_hi = sum(shifted_hi) / n
    ext_hi = 0
    for _ in range(n_permutations):
        s_lo = 0.0
        s_hi = 0.0
        for x_lo, x_hi in zip(shifted_lo, shifted_hi):
            sgn = 1.0 if rng_p.random() < 0.5 else -1.0
            s_lo += sgn * x_lo
            s_hi += sgn * x_hi
        if (s_lo / n) >= obs_lo - 1e-12:
            ext_lo += 1
        if (s_hi / n) <= obs_hi + 1e-12:
            ext_hi += 1
    p_lower_perm = round((ext_lo + 1.0) / (n_permutations + 1.0), 6)
    p_upper_perm = round((ext_hi + 1.0) / (n_permutations + 1.0), 6)
    p_tost_perm = round(max(p_lower_perm, p_upper_perm), 6)

    p_two_sided_diff = paired_permutation_p_value(diffs, n_permutations=n_permutations, seed=seed)
    equivalent = bool(
        ci90 is not None
        and ci90[0] > -margin
        and ci90[1] < margin
        and p_tost_boot < alpha
    )
    if equivalent:
        conclusion = "equivalent"
    elif p_two_sided_diff < alpha:
        conclusion = "significantly_different"
    else:
        conclusion = "inconclusive"

    return {
        "n": n,
        "margin": margin,
        "alpha": alpha,
        "mean_diff": round(mean_diff, 6),
        "ci90": ci90,
        "ci95": ci95,
        "p_lower_boot": p_lower_boot,
        "p_upper_boot": p_upper_boot,
        "p_tost_boot": p_tost_boot,
        "p_lower_perm": p_lower_perm,
        "p_upper_perm": p_upper_perm,
        "p_tost_perm": p_tost_perm,
        "p_two_sided_diff": p_two_sided_diff,
        "equivalent": equivalent,
        "conclusion": conclusion,
        "bootstrap_iterations": n_bootstrap,
        "permutation_iterations": n_permutations,
    }
