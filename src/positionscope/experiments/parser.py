"""Strict and fenced JSON response parsing for LLM outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_LEADING_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?", re.IGNORECASE)
_TRUNC_ANSWER_RE = re.compile(r'"answer"\s*:\s*("(?:\\.|[^"\\])*")')
_TRUNC_EVIDENCE_BLOCK_RE = re.compile(r'"evidence_ids"\s*:\s*\[([^\]]*)')
_JSON_STRING_RE = re.compile(r'"((?:\\.|[^"\\])*)"')
_TRUNC_ABSTAINED_RE = re.compile(r'"abstained"\s*:\s*(true|false)', re.IGNORECASE)


@dataclass
class ParsedQAResponse:
    answer: str = ""
    evidence_ids: List[str] = field(default_factory=list)
    abstained: bool = False
    parse_status: str = "ok"  # ok | fenced_ok | truncated_recovered | parse_error


def _parse_bool(val: Any) -> bool:
    """Safely parse JSON boolean values, handling string-typed 'false'/'true'."""
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("false", "0", "no", "n", "none", "null", ""):
        return False
    if s in ("true", "1", "yes", "y"):
        return True
    return False


def _normalize_evidence_ids(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        val = raw.strip()
        return [val] if val else []
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [str(raw).strip()]


def _recover_truncated_json(raw_text: str) -> ParsedQAResponse | None:
    """Conservatively recover a complete `"answer"` string from a truncated JSON object.

    Handles outputs cut off at max_output_tokens (e.g., runaway `evidence_ids` loops)
    only when the output begins as a JSON object and contains a complete, closed
    JSON string literal for `"answer"`.
    """
    stripped = _LEADING_FENCE_RE.sub("", raw_text.strip())
    if not stripped.startswith("{"):
        return None
    ans_match = _TRUNC_ANSWER_RE.search(stripped)
    if not ans_match:
        return None
    try:
        answer_val = json.loads(ans_match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(answer_val, str):
        return None

    evidence_ids: List[str] = []
    ev_match = _TRUNC_EVIDENCE_BLOCK_RE.search(stripped)
    if ev_match:
        seen = set()
        for m in _JSON_STRING_RE.finditer(ev_match.group(1)):
            try:
                item = json.loads(f'"{m.group(1)}"').strip()
            except json.JSONDecodeError:
                continue
            if item and item not in seen:
                seen.add(item)
                evidence_ids.append(item)

    abstained = False
    abs_match = _TRUNC_ABSTAINED_RE.search(stripped)
    if abs_match:
        abstained = abs_match.group(1).lower() == "true"

    return ParsedQAResponse(
        answer=answer_val.strip(),
        evidence_ids=evidence_ids,
        abstained=abstained,
        parse_status="truncated_recovered",
    )


def parse_qa_response(raw_text: str) -> ParsedQAResponse:
    """Parse structured QA JSON response strictly, then retry after stripping Markdown fences.

    If parsing fails, returns parse_status='parse_error' without fabricating an answer.
    """
    if not raw_text or not raw_text.strip():
        return ParsedQAResponse(parse_status="parse_error")

    cleaned = raw_text.strip()
    data: Any = None
    parse_status = "ok"

    # 1. Strict JSON parse first
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # 2. Strip Markdown code fences and retry
        match = _FENCE_RE.match(cleaned)
        if match:
            inner = match.group(1).strip()
            try:
                data = json.loads(inner)
                parse_status = "fenced_ok"
            except json.JSONDecodeError:
                recovered = _recover_truncated_json(inner)
                return recovered if recovered is not None else ParsedQAResponse(parse_status="parse_error")
        else:
            recovered = _recover_truncated_json(cleaned)
            return recovered if recovered is not None else ParsedQAResponse(parse_status="parse_error")

    if not isinstance(data, dict):
        return ParsedQAResponse(parse_status="parse_error")

    if "answer" not in data:
        return ParsedQAResponse(parse_status="parse_error")

    answer_raw = data.get("answer")
    answer = "" if answer_raw is None else str(answer_raw).strip()
    evidence_ids = _normalize_evidence_ids(data.get("evidence_ids"))
    abstained = _parse_bool(data.get("abstained", False))

    return ParsedQAResponse(
        answer=answer,
        evidence_ids=evidence_ids,
        abstained=abstained,
        parse_status=parse_status,
    )


def parse_hierarchical_extraction(raw_text: str) -> List[Dict[str, str]]:
    """Parse stage-1 hierarchical evidence extraction output into source-ID-preserving items."""
    if not raw_text or not raw_text.strip():
        return []
    cleaned = raw_text.strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = _FENCE_RE.match(cleaned)
        if not match:
            return []
        try:
            data = json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            return []

    if not isinstance(data, dict):
        return []
    items = data.get("extracted_evidence")
    if not isinstance(items, list):
        return []

    normalized: List[Dict[str, str]] = []
    for item in items:
        if isinstance(item, dict) and item.get("chunk_id") and item.get("statement"):
            normalized.append(
                {
                    "chunk_id": str(item["chunk_id"]).strip(),
                    "statement": str(item["statement"]).strip(),
                }
            )
    return normalized
