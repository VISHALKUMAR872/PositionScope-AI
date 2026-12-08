"""Retrieval Recall@K, Evidence Precision/Recall, and RAG failure categorization."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from positionscope.evaluation.stats import bootstrap_mean_ci
from positionscope.schemas import TestCaseResult


def retrieval_recall_at_k(
    retrieved_ids: Sequence[str],
    gold_evidence_ids: Sequence[str],
) -> Optional[float]:
    """Compute fraction of gold evidence IDs present in retrieved_ids.

    Returns None when gold_evidence_ids is empty.
    """
    gold = set(gold_evidence_ids)
    if not gold:
        return None
    retrieved = set(retrieved_ids)
    return round(len(gold & retrieved) / float(len(gold)), 6)


def evidence_precision_recall(
    predicted_evidence_ids: Sequence[str],
    gold_evidence_ids: Sequence[str],
) -> Tuple[Optional[float], Optional[float]]:
    """Compute citation/evidence precision and recall.

    Zero-denominator convention:
    - If gold_evidence_ids is empty: returns (None, None).
    - If predicted_evidence_ids is empty while gold is non-empty: returns (0.0, 0.0).
    """
    gold = set(gold_evidence_ids)
    if not gold:
        return None, None

    pred = set(predicted_evidence_ids)
    if not pred:
        return 0.0, 0.0

    hits = len(pred & gold)
    precision = round(hits / float(len(pred)), 6)
    recall = round(hits / float(len(gold)), 6)
    return precision, recall


def categorize_outcome(result: TestCaseResult) -> str:
    """Categorize a test case outcome to separate retrieval vs generation failures."""
    if result.status != "completed" or result.parse_status in ("parse_error", "provider_error"):
        return "provider_or_parse_failure"

    if result.evaluation_mode == "end_to_end_rag":
        if result.retrieval_recall_at_k is not None and result.retrieval_recall_at_k <= 0.0:
            return "evidence_not_retrieved"
        if result.answer_exact_match >= 1.0:
            return "retrieved_and_correct"
        return "retrieved_but_incorrect"

    # Controlled oracle mode (evidence is always present)
    if result.answer_exact_match >= 1.0:
        return "oracle_correct"
    return "oracle_incorrect"


def summarize_failure_breakdown(results: Sequence[TestCaseResult]) -> Dict[str, int]:
    """Count outcome categories across a sequence of TestCaseResult records."""
    counts: Dict[str, int] = {}
    for res in results:
        cat = categorize_outcome(res)
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def classify_question_category(
    question: str,
    gold_answer: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Deterministically classify a benchmark question into an analytical category."""
    meta = metadata or {}
    norm_gold = (gold_answer or "").strip().lower()
    if norm_gold in ("yes", "no"):
        return "yes_no"

    raw_type = str(meta.get("question_type") or meta.get("type") or "").strip().lower()
    if raw_type == "comparison":
        return "comparison"

    q = (question or "").strip().lower()
    if any(tok in q for tok in ("same ", "both ", "older", "younger", "larger", "smaller", "more ", "less ", "earlier", "later", "compare", "either ")):
        return "comparison"
    if q.startswith(("when ", "what year", "in what year", "how many", "how much", "how long", "how old")) or "what year" in q:
        return "temporal_numeric"
    if q.startswith(("who ", "whose ", "whom ")) or "who directed" in q or "who wrote" in q:
        return "person_entity"
    if q.startswith(("where ", "in which city", "in which country", "which country", "which city", "which state")):
        return "location_entity"
    if raw_type == "bridge":
        return "bridge_entity"
    return "other"


def compute_error_analysis_by_category(
    results: Sequence[TestCaseResult],
    *,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Break down accuracy, parse errors, recovery rate, and abstentions by question category.

    Aggregates EM and F1 by unique `case_id` first to prevent pseudoreplication across
    repeated position bins and context lengths.
    """
    groups: Dict[str, List[TestCaseResult]] = {}
    for res in results:
        cat = res.question_category or classify_question_category(
            res.question, res.gold_answer, res.metadata
        )
        groups.setdefault(cat, []).append(res)

    rows: List[Dict[str, Any]] = []
    for cat, items in sorted(groups.items(), key=lambda kv: (-len({r.case_id for r in kv[1]}), kv[0])):
        total = len(items)
        completed = [r for r in items if r.status == "completed"]
        n_comp = len(completed)
        by_case: Dict[str, List[TestCaseResult]] = {}
        for r in completed:
            by_case.setdefault(r.case_id, []).append(r)

        n_unique_cases = len(by_case)
        case_ems = [sum(r.answer_exact_match for r in cr) / len(cr) for cr in by_case.values()]
        case_f1s = [sum(r.answer_f1 for r in cr) / len(cr) for cr in by_case.values()]

        case_mean_em = round(sum(case_ems) / n_unique_cases, 6) if n_unique_cases else None
        case_mean_f1 = round(sum(case_f1s) / n_unique_cases, 6) if n_unique_cases else None

        parse_err = sum(1 for r in items if r.parse_status == "parse_error")
        recovered = sum(1 for r in items if r.parse_status == "truncated_recovered")
        abstained = sum(1 for r in completed if r.abstained)
        rows.append(
            {
                "question_category": cat,
                "n_unique_cases": n_unique_cases,
                "total_records": total,
                "completed_records": n_comp,
                "mean_em": case_mean_em,
                "mean_em_ci95": bootstrap_mean_ci(case_ems, seed=seed),
                "mean_f1": case_mean_f1,
                "mean_f1_ci95": bootstrap_mean_ci(case_f1s, seed=seed),
                "parse_error_rate": round(parse_err / total, 6) if total else 0.0,
                "truncated_recovered_rate": round(recovered / total, 6) if total else 0.0,
                "abstained_rate": round(abstained / n_comp, 6) if n_comp else 0.0,
                "error_rate": round((total - n_comp) / total, 6) if total else 0.0,
            }
        )
    return rows
