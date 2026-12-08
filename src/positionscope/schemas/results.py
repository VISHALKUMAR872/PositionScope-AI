"""Per-case result and aggregate summary schemas."""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional

from pydantic import Field

from positionscope.schemas.base import CompatModel
from positionscope.schemas.documents import utc_now_iso


class TestCaseResult(CompatModel):
    __test__: ClassVar[bool] = False  # Prevent pytest from collecting this schema as a test class

    result_id: str
    run_id: str
    case_id: str
    provider: str
    model: str
    model_version: Optional[str] = None
    evaluation_mode: str
    strategy: str
    pipeline_type: str = "single_pass"  # single_pass | hierarchical
    context_length_chunks: int
    context_tokens: int
    requested_position: Optional[int] = None
    actual_position: Optional[float] = None
    evidence_positions: List[float] = Field(default_factory=list)
    evidence_span: Optional[float] = None
    question_category: Optional[str] = None
    question: str
    predicted_answer: str = ""
    gold_answer: str = ""  # Local evaluation only; never sent to provider
    answer_exact_match: float = 0.0
    answer_f1: float = 0.0
    predicted_evidence_ids: List[str] = Field(default_factory=list)
    gold_evidence_ids: List[str] = Field(default_factory=list)  # Local evaluation only
    evidence_precision: Optional[float] = None
    evidence_recall: Optional[float] = None
    retrieval_recall_at_k: Optional[float] = None
    retrieved_chunk_ids: List[str] = Field(default_factory=list)
    context_chunk_ids: List[str] = Field(default_factory=list)
    abstained: bool = False
    parse_status: str = "ok"  # ok | fenced_ok | parse_error | provider_error
    raw_response: Optional[str] = None
    rendered_context: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    model_calls: int = 1
    latency_ms: float = 0.0
    status: str = "completed"  # completed | error
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    seed: int = 42
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
