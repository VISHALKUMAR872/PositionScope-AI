"""Dataset quality and readiness validator."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from positionscope.schemas import (
    BenchmarkCase,
    ChunkRecord,
    DatasetValidationReport,
    ValidationIssue,
)


def validate_dataset(
    dataset_id: str,
    cases: Sequence[BenchmarkCase],
    chunks: Sequence[ChunkRecord],
    *,
    requested_context_lengths: Optional[Sequence[int]] = None,
) -> DatasetValidationReport:
    """Validate benchmark cases against the corpus chunks and context length requirements."""
    chunk_map: Dict[str, ChunkRecord] = {c.chunk_id: c for c in chunks}
    errors: List[ValidationIssue] = []
    warnings: List[ValidationIssue] = []
    seen_case_ids: set[str] = set()
    valid_case_count = 0
    max_req_len = max(requested_context_lengths) if requested_context_lengths else 0
    min_supported_len: Optional[int] = None

    if not cases:
        errors.append(
            ValidationIssue(
                code="empty_dataset",
                message="Dataset contains no benchmark cases.",
            )
        )

    for idx, case in enumerate(cases, start=1):
        case_ok = True

        if not case.case_id.strip():
            errors.append(
                ValidationIssue(
                    row_number=idx,
                    code="missing_case_id",
                    message=f"Case #{idx} has an empty case_id.",
                )
            )
            case_ok = False
        elif case.case_id in seen_case_ids:
            errors.append(
                ValidationIssue(
                    row_number=idx,
                    case_id=case.case_id,
                    code="duplicate_case_id",
                    message=f"Duplicate case_id '{case.case_id}'.",
                )
            )
            case_ok = False
        else:
            seen_case_ids.add(case.case_id)

        if not case.question.strip():
            errors.append(
                ValidationIssue(
                    row_number=idx,
                    case_id=case.case_id,
                    code="missing_question",
                    message=f"Case '{case.case_id}' is missing a question.",
                )
            )
            case_ok = False

        if not case.gold_answer.strip():
            errors.append(
                ValidationIssue(
                    row_number=idx,
                    case_id=case.case_id,
                    code="missing_gold_answer",
                    message=f"Case '{case.case_id}' is missing a gold_answer.",
                )
            )
            case_ok = False

        if not case.evidence_ids:
            errors.append(
                ValidationIssue(
                    row_number=idx,
                    case_id=case.case_id,
                    code="missing_evidence_ids",
                    message=f"Case '{case.case_id}' has no evidence_ids.",
                )
            )
            case_ok = False
        else:
            for ev_id in case.evidence_ids:
                if ev_id not in chunk_map:
                    errors.append(
                        ValidationIssue(
                            row_number=idx,
                            case_id=case.case_id,
                            code="unknown_evidence_id",
                            message=f"Case '{case.case_id}' references unknown evidence chunk '{ev_id}'.",
                        )
                    )
                    case_ok = False
                elif not chunk_map[ev_id].text.strip():
                    errors.append(
                        ValidationIssue(
                            row_number=idx,
                            case_id=case.case_id,
                            code="empty_evidence_text",
                            message=f"Case '{case.case_id}' evidence chunk '{ev_id}' has empty text.",
                        )
                    )
                    case_ok = False

        # Validate explicit distractors if given, or count corpus fallback distractors
        ev_set = set(case.evidence_ids)
        if case.distractor_ids:
            valid_distractors = [d for d in case.distractor_ids if d in chunk_map and d not in ev_set]
            unknown_distractors = [d for d in case.distractor_ids if d not in chunk_map]
            if unknown_distractors:
                warnings.append(
                    ValidationIssue(
                        row_number=idx,
                        case_id=case.case_id,
                        severity="warning",
                        code="unknown_distractor_id",
                        message=(
                            f"Case '{case.case_id}' has {len(unknown_distractors)} unknown distractor ID(s): "
                            f"{', '.join(unknown_distractors[:3])}."
                        ),
                    )
                )
        else:
            valid_distractors = [cid for cid in chunk_map if cid not in ev_set]

        available_total = len(ev_set & set(chunk_map.keys())) + len(valid_distractors)
        if min_supported_len is None or available_total < min_supported_len:
            min_supported_len = available_total

        if max_req_len > 0 and available_total < max_req_len:
            errors.append(
                ValidationIssue(
                    row_number=idx,
                    case_id=case.case_id,
                    code="insufficient_distractors",
                    message=(
                        f"Case '{case.case_id}' has only {available_total} available chunk(s) "
                        f"({len(case.evidence_ids)} evidence + {len(valid_distractors)} distractors), "
                        f"fewer than requested context length {max_req_len}."
                    ),
                )
            )
            case_ok = False

        if requested_context_lengths:
            for req_len in requested_context_lengths:
                if req_len < len(case.evidence_ids):
                    errors.append(
                        ValidationIssue(
                            row_number=idx,
                            case_id=case.case_id,
                            code="context_shorter_than_evidence",
                            message=(
                                f"Case '{case.case_id}' requires {len(case.evidence_ids)} evidence chunk(s), "
                                f"which exceeds requested context length {req_len}."
                            ),
                        )
                    )
                    case_ok = False

        if case_ok:
            valid_case_count += 1

    return DatasetValidationReport(
        dataset_id=dataset_id,
        is_valid=len(errors) == 0,
        total_cases=len(cases),
        valid_cases=valid_case_count,
        total_chunks=len(chunks),
        max_supported_context_length=min_supported_len or 0,
        errors=errors,
        warnings=warnings,
    )
