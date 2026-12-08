"""Dataset, benchmark case, and validation schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import Field

from positionscope.schemas.base import CompatModel
from positionscope.schemas.documents import utc_now_iso


class DatasetRecord(CompatModel):
    dataset_id: str
    name: str
    description: str = ""
    source_type: str = "synthetic"  # synthetic | imported | custom
    seed: Optional[int] = None
    case_count: int = 0
    chunk_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class BenchmarkCase(CompatModel):
    case_id: str
    dataset_id: str = ""
    question: str
    gold_answer: str
    answer_aliases: List[str] = Field(default_factory=list)
    evidence_ids: List[str] = Field(default_factory=list)
    distractor_ids: List[str] = Field(default_factory=list)
    domain: str = "general"
    difficulty: str = "medium"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ValidationIssue(CompatModel):
    row_number: Optional[int] = None
    case_id: Optional[str] = None
    severity: str = "error"  # error | warning
    code: str
    message: str


class DatasetValidationReport(CompatModel):
    dataset_id: str
    is_valid: bool
    total_cases: int
    valid_cases: int
    total_chunks: int
    max_supported_context_length: int
    errors: List[ValidationIssue] = Field(default_factory=list)
    warnings: List[ValidationIssue] = Field(default_factory=list)
