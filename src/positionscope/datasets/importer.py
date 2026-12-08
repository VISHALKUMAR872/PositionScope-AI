"""JSONL and CSV benchmark dataset importers with row-level error reporting."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

from positionscope.schemas import BenchmarkCase, ValidationIssue


@dataclass
class ImportResult:
    cases: List[BenchmarkCase] = field(default_factory=list)
    errors: List[ValidationIssue] = field(default_factory=list)
    total_rows: int = 0

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0


def _parse_list_field(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        # Support JSON array strings or pipe/semicolon separated strings in CSV
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        sep = "|" if "|" in text else ";"
        return [part.strip() for part in text.split(sep) if part.strip()]
    return [str(raw).strip()]


def _row_to_case(
    row: Dict[str, Any], *, row_number: int, dataset_id: str
) -> tuple[BenchmarkCase | None, List[ValidationIssue]]:
    issues: List[ValidationIssue] = []
    case_id = str(row.get("case_id", "") or "").strip()
    question = str(row.get("question", "") or "").strip()
    gold_answer = str(row.get("gold_answer", "") or "").strip()
    evidence_ids = _parse_list_field(row.get("evidence_ids"))
    distractor_ids = _parse_list_field(row.get("distractor_ids"))
    answer_aliases = _parse_list_field(row.get("answer_aliases"))
    domain = str(row.get("domain", "general") or "general").strip()
    difficulty = str(row.get("difficulty", "medium") or "medium").strip()

    if not case_id:
        issues.append(
            ValidationIssue(
                row_number=row_number,
                code="missing_case_id",
                message=f"Row {row_number}: missing required 'case_id'.",
            )
        )
    if not question:
        issues.append(
            ValidationIssue(
                row_number=row_number,
                case_id=case_id or None,
                code="missing_question",
                message=f"Row {row_number}: missing required 'question'.",
            )
        )
    if not gold_answer:
        issues.append(
            ValidationIssue(
                row_number=row_number,
                case_id=case_id or None,
                code="missing_gold_answer",
                message=f"Row {row_number}: missing required 'gold_answer'.",
            )
        )
    if not evidence_ids:
        issues.append(
            ValidationIssue(
                row_number=row_number,
                case_id=case_id or None,
                code="missing_evidence_ids",
                message=f"Row {row_number}: 'evidence_ids' must contain at least one chunk ID.",
            )
        )

    if issues:
        return None, issues

    raw_meta = row.get("metadata")
    metadata: Dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    case = BenchmarkCase(
        case_id=case_id,
        dataset_id=dataset_id,
        question=question,
        gold_answer=gold_answer,
        answer_aliases=answer_aliases,
        evidence_ids=evidence_ids,
        distractor_ids=distractor_ids,
        domain=domain,
        difficulty=difficulty,
        metadata=metadata,
    )
    return case, []


def import_jsonl(content: str, *, dataset_id: str) -> ImportResult:
    """Parse JSONL benchmark content, collecting all row-level errors without silent drops."""
    result = ImportResult()
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        result.total_rows += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            result.errors.append(
                ValidationIssue(
                    row_number=line_no,
                    code="invalid_json",
                    message=f"Line {line_no}: invalid JSON ({exc.msg}).",
                )
            )
            continue
        if not isinstance(obj, dict):
            result.errors.append(
                ValidationIssue(
                    row_number=line_no,
                    code="invalid_row_type",
                    message=f"Line {line_no}: expected a JSON object.",
                )
            )
            continue
        case, issues = _row_to_case(obj, row_number=line_no, dataset_id=dataset_id)
        if issues:
            result.errors.extend(issues)
        elif case is not None:
            result.cases.append(case)
    return result


def import_csv(content: str, *, dataset_id: str) -> ImportResult:
    """Parse CSV benchmark content, collecting all row-level errors without silent drops."""
    result = ImportResult()
    reader = csv.DictReader(io.StringIO(content))
    if not reader.fieldnames:
        result.errors.append(
            ValidationIssue(
                row_number=1,
                code="empty_csv",
                message="CSV file has no header row.",
            )
        )
        return result

    for row_no, row in enumerate(reader, start=2):
        if not any((v or "").strip() for v in row.values()):
            continue
        result.total_rows += 1
        case, issues = _row_to_case(row, row_number=row_no, dataset_id=dataset_id)
        if issues:
            result.errors.extend(issues)
        elif case is not None:
            result.cases.append(case)
    return result
