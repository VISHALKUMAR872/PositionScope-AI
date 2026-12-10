"""Experiment configuration, planning, and run metadata schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pydantic
from pydantic import Field

from positionscope.schemas.base import CompatModel
from positionscope.schemas.documents import utc_now_iso

_PYDANTIC_V2 = hasattr(pydantic, "field_validator")
if _PYDANTIC_V2:
    from pydantic import field_validator as _field_validator  # type: ignore[attr-defined]
else:
    from pydantic import validator as _field_validator  # type: ignore[assignment,no-redef]

VALID_EVALUATION_MODES = ("controlled_oracle", "end_to_end_rag")
VALID_STRATEGIES = (
    "baseline_order",
    "oracle_relevance_first",
    "relevance_first",
    "balanced_edge",
    "random_order",
    "hierarchical",
    "closed_book",
    "gold_only",
)
VALID_PROVIDERS = ("mock", "ollama", "openai_compatible")
VALID_RETRIEVAL_METHODS = ("bm25", "tfidf_cosine", "dense", "hybrid")
VALID_DISTRACTOR_MODES = ("hard_negative", "low_relevance_padding", "neutral_filler")
VALID_PROMPT_TEMPLATES = (
    "default",
    "json_q_after",
    "json_q_after_schema_before",
    "json_q_before_schema_after",
    "json_q_sandwich",
    "forced_answer",
    "forced_answer_q_after",
)


class ExperimentConfig(CompatModel):
    experiment_name: str = "baseline_position_sensitivity"
    dataset_id: str
    evaluation_mode: str = "controlled_oracle"
    provider: str = "mock"
    model: str = "mock-position-v1"
    temperature: float = 0.0
    max_output_tokens: int = 512
    context_lengths: List[int] = Field(default_factory=lambda: [5, 10])
    position_bins: List[int] = Field(default_factory=lambda: [0, 25, 50, 75, 100])
    strategies: List[str] = Field(
        default_factory=lambda: ["baseline_order", "oracle_relevance_first", "balanced_edge"]
    )
    random_seed: int = 42
    max_cases: Optional[int] = 10
    retrieval_method: str = "bm25"
    retrieval_top_k: Optional[int] = None
    use_reranker: bool = False
    max_workers: int = 1
    requests_per_minute: Optional[float] = None
    hierarchical_group_size: int = 4
    edge_single_evidence_side: str = "beginning"  # beginning | end
    distractor_mode: str = "hard_negative"  # hard_negative | low_relevance_padding | neutral_filler
    max_hard_distractors: Optional[int] = None
    num_ctx: Optional[int] = None
    prompt_version: str = "v1.1"
    prompt_template: str = "default"
    store_rendered_context: bool = True
    notes: str = ""

    @_field_validator("evaluation_mode")
    @classmethod
    def _check_mode(cls, v: str) -> str:
        if v not in VALID_EVALUATION_MODES:
            raise ValueError(f"evaluation_mode must be one of {VALID_EVALUATION_MODES}")
        return v

    @_field_validator("provider")
    @classmethod
    def _check_provider(cls, v: str) -> str:
        if v not in VALID_PROVIDERS:
            raise ValueError(f"provider must be one of {VALID_PROVIDERS}")
        return v

    @_field_validator("retrieval_method")
    @classmethod
    def _check_retrieval_method(cls, v: str) -> str:
        if v not in VALID_RETRIEVAL_METHODS:
            raise ValueError(f"retrieval_method must be one of {VALID_RETRIEVAL_METHODS}")
        return v

    @_field_validator("distractor_mode")
    @classmethod
    def _check_distractor_mode(cls, v: str) -> str:
        if v not in VALID_DISTRACTOR_MODES:
            raise ValueError(f"distractor_mode must be one of {VALID_DISTRACTOR_MODES}")
        return v

    @_field_validator("prompt_template")
    @classmethod
    def _check_prompt_template(cls, v: str) -> str:
        if v not in VALID_PROMPT_TEMPLATES:
            raise ValueError(f"prompt_template must be one of {VALID_PROMPT_TEMPLATES}")
        return v

    @_field_validator("max_workers")
    @classmethod
    def _check_max_workers(cls, v: int) -> int:
        if v < 1 or v > 8:
            raise ValueError("max_workers must be between 1 and 8")
        return v

    @_field_validator("context_lengths")
    @classmethod
    def _check_lengths(cls, v: List[int]) -> List[int]:
        if not v or any(x <= 0 for x in v):
            raise ValueError("context_lengths must be a non-empty list of positive integers")
        return sorted(set(v))

    @_field_validator("position_bins")
    @classmethod
    def _check_bins(cls, v: List[int]) -> List[int]:
        if not v or any(x < 0 or x > 100 for x in v):
            raise ValueError("position_bins must contain values between 0 and 100")
        return sorted(set(v))

    @_field_validator("strategies")
    @classmethod
    def _check_strategies(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError("At least one strategy must be selected")
        for s in v:
            if s not in VALID_STRATEGIES:
                raise ValueError(f"Unsupported strategy '{s}'. Valid: {VALID_STRATEGIES}")
        return list(dict.fromkeys(v))


class ExperimentPlan(CompatModel):
    dataset_id: str
    selected_case_count: int
    total_conditions: int
    estimated_model_calls: int
    estimated_prompt_tokens: int
    estimated_completion_tokens: int
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    is_valid: bool = True


class ExperimentRunRecord(CompatModel):
    run_id: str
    experiment_name: str
    dataset_id: str
    evaluation_mode: str
    provider: str
    model: str
    model_digest: Optional[str] = None
    model_metadata: Dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending | running | completed | cancelled | failed
    total_planned: int = 0
    completed_count: int = 0
    error_count: int = 0
    prompt_version: str = "v1.1"
    prompt_hash: str = ""
    config_json: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None
