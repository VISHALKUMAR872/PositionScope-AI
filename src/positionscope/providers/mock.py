"""Deterministic mock LLM provider for offline testing and workflow demos.

IMPORTANT: Output from MockLLMProvider is strictly synthetic and must NEVER be
reported as real LLM empirical evidence.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Optional, Tuple

from positionscope.context.token_counter import TokenCounter
from positionscope.providers.base import LLMProvider, ProviderError, ProviderResponse

_CHUNK_HEADER_RE = re.compile(r"\[Chunk ID:\s*([^|\]]+)(?:\|[^\]]*)?\]\n(.*?)(?=\n\n\[Chunk ID:|\Z)", re.DOTALL)
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "for", "in", "to", "on", "at", "by", "or",
    "and", "how", "many", "long", "does", "do", "are", "be", "from", "with", "within",
    "under", "must", "may", "can", "into", "after", "before", "that", "which", "who",
}

# Patterns for concise factual value extraction strictly from the matched passage text
_VALUE_PATTERNS = [
    re.compile(r"minimum attendance requirement of\s+([0-9]+%)", re.IGNORECASE),
    re.compile(r"within\s+([0-9]+\s+calendar days)", re.IGNORECASE),
    re.compile(r"at least\s+([0-9]+)\s+faculty members", re.IGNORECASE),
    re.compile(r"overdue fee of\s+(\$[0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    re.compile(r"maximum of\s+([0-9]+\s+credits)", re.IGNORECASE),
    re.compile(r"maximum consecutive duration of\s+([0-9]+\s+semesters)", re.IGNORECASE),
    re.compile(r"battery life of\s+([0-9]+\s+hours)", re.IGNORECASE),
    re.compile(r"certified\s+(IP[0-9]{2})", re.IGNORECASE),
    re.compile(r"minimum operating temperature of\s+(-?[0-9]+°C)", re.IGNORECASE),
    re.compile(r"hardware warranty of\s+([0-9]+\s+years)", re.IGNORECASE),
    re.compile(r"input wattage of\s+([0-9]+W)", re.IGNORECASE),
    re.compile(r"sampling rate of\s+([0-9]+\s+kHz)", re.IGNORECASE),
    re.compile(r"ergonomic stipend of\s+(\$[0-9,]+)", re.IGNORECASE),
    re.compile(r"eligible for\s+([0-9]+\s+weeks)", re.IGNORECASE),
    re.compile(r"maximum of\s+([0-9]+\s+days)", re.IGNORECASE),
    re.compile(r"development budget of\s+(\$[0-9,]+)", re.IGNORECASE),
    re.compile(r"earns\s+([0-9]+\s+hours)", re.IGNORECASE),
    re.compile(r"hotline within\s+([0-9]+\s+hours)", re.IGNORECASE),
    re.compile(r"per diem limit of\s+(\$[0-9,]+)", re.IGNORECASE),
    re.compile(r"at least\s+([0-9]+\s+days)", re.IGNORECASE),
    re.compile(r"flight duration of\s+([0-9]+\s+hours)", re.IGNORECASE),
    re.compile(r"up to\s+([0-9]+\s+hours)", re.IGNORECASE),
    re.compile(r"submitted within\s+([0-9]+\s+days)", re.IGNORECASE),
    re.compile(r"maximum distance of\s+([0-9]+\s+miles)", re.IGNORECASE),
    re.compile(r"rate limit of\s+([0-9]+\s+requests per minute)", re.IGNORECASE),
    re.compile(r"expiration lifetime of\s+([0-9]+\s+minutes)", re.IGNORECASE),
    re.compile(r"retained for\s+([0-9]+\s+days)", re.IGNORECASE),
    re.compile(r"payload size of\s+([0-9]+\s+MB)", re.IGNORECASE),
    re.compile(r"protocol version of\s+(TLS\s+[0-9.]+)", re.IGNORECASE),
    re.compile(r"maximum of\s+([0-9]+\s+retries)", re.IGNORECASE),
]


class MockLLMProvider(LLMProvider):
    """Deterministic local mock provider for CI tests and offline demonstrations.

    Reads only the prompt messages passed to `generate()` (never gold labels).
    Optionally simulates a mild U-shaped position-sensitivity effect for demo charts.
    """

    provider_name = "mock"

    def __init__(
        self,
        *,
        simulate_position_bias: bool = True,
        fail_on_call_indices: Optional[set[int]] = None,
    ) -> None:
        self.simulate_position_bias = simulate_position_bias
        self.fail_on_call_indices = fail_on_call_indices or set()
        self._call_counter = 0
        self._counter = TokenCounter()

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str = "mock-position-v1",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        self._call_counter += 1
        if self._call_counter in self.fail_on_call_indices:
            raise ProviderError(
                f"Simulated transient failure on call #{self._call_counter}.",
                error_type="simulated_error",
                retryable=False,
            )

        user_msg = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        prompt_tokens = sum(self._counter.count(m.get("content", "")) for m in messages)

        # Distinguish hierarchical extraction stage from final QA stage
        if "EXTRACT_EVIDENCE_STAGE" in user_msg:
            response_text = self._handle_hierarchical_extraction(user_msg)
        else:
            response_text = self._handle_qa(user_msg)

        completion_tokens = self._counter.count(response_text)
        return ProviderResponse(
            text=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=round(12.0 + (prompt_tokens * 0.015), 2),
            model_name=model,
            provider_name=self.provider_name,
            finish_reason="stop",
            raw_metadata={"mock": True, "warning": "Synthetic mock output; not real LLM behavior."},
        )

    def _extract_question_and_chunks(self, user_msg: str) -> Tuple[str, List[Tuple[str, str]]]:
        q_match = re.search(r"Question:\s*\n(.*?)\n\nDocument context:", user_msg, re.DOTALL)
        question = q_match.group(1).strip() if q_match else user_msg[:200]
        chunks = [(m.group(1).strip(), m.group(2).strip()) for m in _CHUNK_HEADER_RE.finditer(user_msg)]
        return question, chunks

    def _score_chunk(self, question: str, text: str) -> int:
        q_terms = {w for w in _WORD_RE.findall(question.lower()) if w not in _STOPWORDS and len(w) > 2}
        t_terms = set(_WORD_RE.findall(text.lower()))
        return len(q_terms & t_terms)

    def _extract_answer_from_text(self, text: str) -> str:
        for pat in _VALUE_PATTERNS:
            m = pat.search(text)
            if m:
                return m.group(1).strip()
        # Fallback: first concise sentence
        first_sent = re.split(r"(?<=[.!?])\s+", text.strip())[0]
        return first_sent[:120]

    def _handle_hierarchical_extraction(self, user_msg: str) -> str:
        question, chunks = self._extract_question_and_chunks(user_msg)
        extracted: List[Dict[str, str]] = []
        for cid, text in chunks:
            if self._score_chunk(question, text) >= 2:
                extracted.append({"chunk_id": cid, "statement": text[:280]})
        return json.dumps({"extracted_evidence": extracted})

    def _handle_qa(self, user_msg: str) -> str:
        question, chunks = self._extract_question_and_chunks(user_msg)
        if not chunks:
            return json.dumps(
                {
                    "answer": "I do not have enough information.",
                    "evidence_ids": [],
                    "abstained": True,
                }
            )

        best_idx = 0
        best_score = -1
        for idx, (_cid, text) in enumerate(chunks):
            score = self._score_chunk(question, text)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_score < 2:
            return json.dumps(
                {
                    "answer": "I do not have enough information.",
                    "evidence_ids": [],
                    "abstained": True,
                }
            )

        best_cid, best_text = chunks[best_idx]
        rel_pos = best_idx / max(len(chunks) - 1, 1)

        # Optional deterministic U-shaped degradation in the middle for demo visualization
        if self.simulate_position_bias and len(chunks) >= 5:
            dist_from_middle = abs(rel_pos - 0.5)
            # Deterministic hash in [0, 1) keyed by question & position
            digest = hashlib.sha256(f"{question}|{best_cid}|{len(chunks)}".encode("utf-8")).hexdigest()
            u_val = int(digest[:8], 16) / float(0xFFFFFFFF)
            # Higher miss probability near 50% middle, lower at 0% / 100% edges
            miss_prob = max(0.0, 0.55 - (dist_from_middle * 1.1))
            if u_val < miss_prob:
                return json.dumps(
                    {
                        "answer": "I do not have enough information.",
                        "evidence_ids": [],
                        "abstained": True,
                    }
                )

        answer = self._extract_answer_from_text(best_text)
        return json.dumps(
            {
                "answer": answer,
                "evidence_ids": [best_cid],
                "abstained": False,
            }
        )

    def check_health(self, model: Optional[str] = None) -> Tuple[bool, str]:
        return True, f"Mock provider ready (model={model or 'mock-position-v1'}, offline deterministic mode)."
