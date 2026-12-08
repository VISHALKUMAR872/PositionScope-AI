"""Controlled-oracle and end-to-end RAG experiment runner with incremental SQLite saves,
bounded concurrency, and crash-safe resume."""

from __future__ import annotations

import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from positionscope.context import (
    TokenCounter,
    build_context_for_strategy,
    format_chunk_block,
)
from positionscope.evaluation import (
    classify_question_category,
    evidence_precision_recall,
    exact_match,
    retrieval_recall_at_k,
    token_f1,
)
from positionscope.experiments.parser import parse_hierarchical_extraction, parse_qa_response
from positionscope.experiments.planner import plan_experiment, positions_for_strategy, select_cases
from positionscope.experiments.prompts import (
    PROMPT_VERSION,
    build_closed_book_messages,
    build_hierarchical_extract_messages,
    build_qa_messages,
    compute_prompt_hash,
)
from positionscope.persistence import Repository
from positionscope.providers import (
    LLMProvider,
    ProviderError,
    ProviderResponse,
    collect_hardware_telemetry,
    sanitize_error_message,
)
from positionscope.retrieval import PassageReranker, create_retriever
from positionscope.schemas import (
    BenchmarkCase,
    ChunkRecord,
    ExperimentConfig,
    ExperimentRunRecord,
    TestCaseResult,
)
from positionscope.schemas.documents import utc_now_iso

ProgressCallback = Callable[[int, int, Optional[TestCaseResult]], None]
CancelCheck = Callable[[], bool]




class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter for bounded API concurrency."""

    def __init__(self, requests_per_minute: float) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be > 0.")
        self.rate_per_sec = requests_per_minute / 60.0
        self.capacity = max(1.0, min(requests_per_minute, 5.0))
        self._tokens = self.capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
                self._last_refill = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_s = (1.0 - self._tokens) / self.rate_per_sec
            time.sleep(min(wait_s, 1.0))


@dataclass
class _TaskSpec:
    order_idx: int
    case: BenchmarkCase
    evidence_chunks: List[ChunkRecord]
    distractor_chunks: List[ChunkRecord]
    retrieved_chunks: Optional[List[ChunkRecord]]
    strategy: str
    context_length: int
    requested_position: Optional[int]
    case_seed: int


class ExperimentRunner:
    """Executes position-bias experiments deterministically with incremental persistence,
    optional bounded concurrency, and crash-safe resume."""

    def __init__(
        self,
        repository: Repository,
        provider: LLMProvider,
        *,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        index_cache_dir: Optional[Path] = None,
    ) -> None:
        self.repo = repository
        self.provider = provider
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.index_cache_dir = index_cache_dir
        self.token_counter = TokenCounter()
        self._db_lock = threading.Lock()
        self._rate_limiter: Optional[TokenBucketRateLimiter] = None

    def run(
        self,
        config: ExperimentConfig,
        *,
        on_progress: Optional[ProgressCallback] = None,
        should_cancel: Optional[CancelCheck] = None,
        resume_run_id: Optional[str] = None,
    ) -> Tuple[ExperimentRunRecord, List[TestCaseResult]]:
        cases = self.repo.get_cases_for_dataset(config.dataset_id)
        chunks = self.repo.get_chunks_for_dataset(config.dataset_id)
        plan = plan_experiment(config, cases, chunks)
        if not plan.is_valid:
            raise ValueError("Invalid experiment configuration: " + "; ".join(plan.errors))

        self._active_model_digest: Optional[str] = None
        if config.num_ctx is not None and hasattr(self.provider, "fixed_num_ctx"):
            self.provider.fixed_num_ctx = int(config.num_ctx)
        self._rate_limiter = (
            TokenBucketRateLimiter(config.requests_per_minute)
            if config.requests_per_minute and config.requests_per_minute > 0
            else None
        )
        selected_cases = select_cases(cases, max_cases=config.max_cases)
        chunk_map: Dict[str, ChunkRecord] = {c.chunk_id: c for c in chunks}
        retriever = (
            create_retriever(config.retrieval_method, chunks, cache_dir=self.index_cache_dir)
            if config.evaluation_mode == "end_to_end_rag"
            else None
        )
        reranker = PassageReranker() if (retriever is not None and config.use_reranker) else None

        completed_keys: set[tuple[str, str, int, Optional[int]]] = set()
        prior_results: List[TestCaseResult] = []
        if resume_run_id:
            existing_run = self.repo.get_experiment_run(resume_run_id)
            if existing_run is None:
                raise ValueError(f"Cannot resume unknown run_id '{resume_run_id}'.")
            run_id = resume_run_id
            run_record = existing_run
            completed_keys = self.repo.get_completed_condition_keys(run_id)
            prior_results = self.repo.get_results_for_run(run_id)
            self.repo.update_experiment_run(run_id, status="running")
        else:
            run_id = f"run_{uuid.uuid4().hex[:12]}"
            model_info = self.provider.get_model_info(config.model) if hasattr(self.provider, "get_model_info") else {}
            model_info = dict(model_info)
            model_info["hardware"] = collect_hardware_telemetry()
            run_record = ExperimentRunRecord(
                run_id=run_id,
                experiment_name=config.experiment_name,
                dataset_id=config.dataset_id,
                evaluation_mode=config.evaluation_mode,
                provider=config.provider,
                model=config.model,
                model_digest=model_info.get("model_digest"),
                model_metadata=model_info,
                status="running",
                total_planned=plan.total_conditions,
                completed_count=0,
                error_count=0,
                prompt_version=PROMPT_VERSION,
                prompt_hash=compute_prompt_hash(config.prompt_template),
                config_json=config.to_dict(),
            )
            self.repo.create_experiment_run(run_record)
        self._active_model_digest = run_record.model_digest

        # Build deterministic task list up front
        fixed_distractors_cache: Dict[Tuple[str, int], List[ChunkRecord]] = {}
        tasks: List[_TaskSpec] = []
        order_idx = 0

        for ctx_len in config.context_lengths:
            for case in selected_cases:
                ev_chunks = [chunk_map[cid] for cid in case.evidence_ids]
                needed_distractors = max(0, ctx_len - len(ev_chunks))
                fixed_distractors_cache[(case.case_id, ctx_len)] = self._deterministic_distractors(
                    case=case,
                    chunk_map=chunk_map,
                    needed=needed_distractors,
                    seed=config.random_seed,
                    distractor_mode=config.distractor_mode,
                    max_hard_distractors=config.max_hard_distractors,
                )

            rag_cache: Dict[str, List[ChunkRecord]] = {}
            if retriever is not None:
                top_k = config.retrieval_top_k or ctx_len
                for case in selected_cases:
                    fetch_k = max(top_k, ctx_len * 2) if reranker is not None else top_k
                    hits = retriever.retrieve(case.question, top_k=fetch_k)
                    if reranker is not None:
                        hits = reranker.rerank(case.question, hits, top_k=top_k)
                    rag_cache[case.case_id] = [h.chunk for h in hits[:ctx_len]]

            for strategy in config.strategies:
                if strategy in ("closed_book", "gold_only") and ctx_len != config.context_lengths[0]:
                    continue
                pos_list = positions_for_strategy(config, strategy)
                for req_pos in pos_list:
                    for case_idx, case in enumerate(selected_cases):
                        canonical_strat = (
                            "oracle_relevance_first"
                            if (config.evaluation_mode == "controlled_oracle" and strategy == "relevance_first")
                            else strategy
                        )
                        effective_ctx_len = (
                            0
                            if strategy == "closed_book"
                            else (len(case.evidence_ids) if strategy == "gold_only" else ctx_len)
                        )
                        cond_key = (case.case_id, canonical_strat, effective_ctx_len, req_pos)
                        if cond_key in completed_keys:
                            order_idx += 1
                            continue
                        tasks.append(
                            _TaskSpec(
                                order_idx=order_idx,
                                case=case,
                                evidence_chunks=[chunk_map[cid] for cid in case.evidence_ids],
                                distractor_chunks=fixed_distractors_cache[(case.case_id, ctx_len)],
                                retrieved_chunks=rag_cache.get(case.case_id) if retriever is not None else None,
                                strategy=strategy,
                                context_length=ctx_len,
                                requested_position=req_pos,
                                case_seed=config.random_seed + (case_idx * 31) + ctx_len,
                            )
                        )
                        order_idx += 1

        new_results_by_order: Dict[int, TestCaseResult] = {}
        completed_count = len(completed_keys)
        error_count = sum(1 for r in prior_results if r.status != "completed")
        cancelled = False

        def _persist_and_notify(task_order: int, res: TestCaseResult) -> None:
            nonlocal completed_count, error_count
            with self._db_lock:
                self.repo.save_test_case_result(res)
                new_results_by_order[task_order] = res
                completed_count += 1
                if res.status != "completed":
                    error_count += 1
                self.repo.update_experiment_run(
                    run_id,
                    completed_count=completed_count,
                    error_count=error_count,
                )
            if on_progress is not None:
                on_progress(completed_count, plan.total_conditions, res)

        if config.max_workers <= 1 or len(tasks) <= 1:
            for spec in tasks:
                if should_cancel is not None and should_cancel():
                    cancelled = True
                    break
                res = self._execute_single_condition(
                    run_id=run_id,
                    config=config,
                    case=spec.case,
                    evidence_chunks=spec.evidence_chunks,
                    distractor_chunks=spec.distractor_chunks,
                    retrieved_chunks=spec.retrieved_chunks,
                    strategy=spec.strategy,
                    context_length=spec.context_length,
                    requested_position=spec.requested_position,
                    case_seed=spec.case_seed,
                )
                _persist_and_notify(spec.order_idx, res)
        else:
            with ThreadPoolExecutor(max_workers=config.max_workers) as pool:
                future_map = {}
                for spec in tasks:
                    if should_cancel is not None and should_cancel():
                        cancelled = True
                        break
                    fut = pool.submit(
                        self._execute_single_condition,
                        run_id=run_id,
                        config=config,
                        case=spec.case,
                        evidence_chunks=spec.evidence_chunks,
                        distractor_chunks=spec.distractor_chunks,
                        retrieved_chunks=spec.retrieved_chunks,
                        strategy=spec.strategy,
                        context_length=spec.context_length,
                        requested_position=spec.requested_position,
                        case_seed=spec.case_seed,
                    )
                    future_map[fut] = spec.order_idx

                for fut in as_completed(future_map):
                    res = fut.result()
                    _persist_and_notify(future_map[fut], res)

        if hasattr(self.provider, "get_runtime_allocation"):
            try:
                alloc = self.provider.get_runtime_allocation(config.model)
                run_record.model_metadata["runtime_allocation"] = alloc
            except Exception:
                pass

        final_status = "cancelled" if cancelled else "completed"
        finished_at = utc_now_iso()
        self.repo.update_experiment_run(
            run_id,
            status=final_status,
            completed_count=completed_count,
            error_count=error_count,
            completed_at=finished_at,
            model_metadata=run_record.model_metadata,
        )
        run_record.status = final_status
        run_record.completed_count = completed_count
        run_record.error_count = error_count
        run_record.completed_at = finished_at

        ordered_new = [new_results_by_order[k] for k in sorted(new_results_by_order)]
        all_results = prior_results + ordered_new
        return run_record, all_results

    def _build_neutral_filler_chunk(
        self,
        case_id: str,
        idx: int,
        target_tokens: int,
        *,
        replaced_chunk_id: Optional[str] = None,
    ) -> ChunkRecord:
        """Build a deterministic, topic-neutral filler chunk matched to exact target_tokens
        using self.token_counter so 40-neutral and 40-hard share the same token budget."""
        base_sentences = [
            "Routine archival record noting standard catalog indexing and chronological storage procedures.",
            "Periodic inventory audits confirm that document identifiers remain sequential and properly filed.",
            "General maintenance logs indicate that shelving intervals and reference labels follow baseline guidelines.",
            "Administrative summaries record routine timestamps without introducing external named entities or facts.",
            "Standard clerical notes verify that folder spacing, archive numbering, and shelf alignment remain uniform.",
            "Internal ledger entries document routine inspection cycles across numbered storage cabinets and trays.",
        ]
        cid = f"filler_{case_id}_{idx:03d}"
        header_overhead = self.token_counter.count(f"[Chunk ID: {cid} | Source: neutral_filler.txt]\n")
        target_body = max(12, int(target_tokens) - header_overhead)
        words: List[str] = []
        cursor = 0
        # Match full formatted block token count (header + body) within +-1 token
        while self.token_counter.count(" ".join(words)) < target_body:
            words.extend(base_sentences[(idx + cursor) % len(base_sentences)].split())
            cursor += 1
        while len(words) > 5 and self.token_counter.count(" ".join(words)) > target_body:
            words.pop()
        text = " ".join(words)
        actual_toks = self.token_counter.count(text)
        return ChunkRecord(
            chunk_id=cid,
            source_document_id="neutral_filler",
            source_filename="neutral_filler.txt",
            chunk_index=idx,
            text=text,
            character_count=len(text),
            token_count=actual_toks,
            tokenization_method=self.token_counter.method_name,
            metadata={"is_neutral_filler": True, "replaced_chunk_id": replaced_chunk_id},
        )

    def _deterministic_distractors(
        self,
        *,
        case: BenchmarkCase,
        chunk_map: Dict[str, ChunkRecord],
        needed: int,
        seed: int,
        distractor_mode: str = "hard_negative",
        max_hard_distractors: Optional[int] = None,
    ) -> List[ChunkRecord]:
        if needed <= 0:
            return []
        ev_set = set(case.evidence_ids)
        hard_pool_ids = (
            [cid for cid in case.distractor_ids if cid in chunk_map and cid not in ev_set]
            if case.distractor_ids
            else sorted(cid for cid in chunk_map if cid not in ev_set)
        )

        stable_seed = seed + sum(ord(ch) for ch in case.case_id) * 17
        rng = random.Random(stable_seed)

        if distractor_mode == "hard_negative":
            shuffled = list(hard_pool_ids)
            rng.shuffle(shuffled)
            return [chunk_map[cid] for cid in shuffled[:needed]]

        if distractor_mode == "low_relevance_padding":
            # Select non-evidence, non-hard-distractor corpus chunks with zero/minimal lexical overlap.
            # When max_hard_distractors is explicitly provided (e.g., 8), retain the exact same base
            # hard-negative chunks as neutral_filler and greedily token-match each remaining natural
            # low-overlap Wikipedia chunk to the replaced hard negative for a clean factorial ablation.
            hard_set = set(hard_pool_ids)
            q_terms = {w.strip(".,?!:;\"'()").lower() for w in case.question.split() if len(w) > 3}
            distant_ids = [cid for cid in sorted(chunk_map) if cid not in ev_set and cid not in hard_set]
            if not distant_ids:
                distant_ids = list(hard_pool_ids)
            rng.shuffle(distant_ids)

            if max_hard_distractors is not None:
                hard_cap = max(0, int(max_hard_distractors))
                n_hard = min(needed, hard_cap, len(hard_pool_ids))
                shuffled_hard = list(hard_pool_ids)
                rng.shuffle(shuffled_hard)
                hard_chunks = [chunk_map[cid] for cid in shuffled_hard[:n_hard]]
                replaced_ids = shuffled_hard[n_hard:needed]
                n_pad = needed - len(hard_chunks)

                sample_ids = distant_ids[: max(n_pad * 12, 600)]
                scored_pool = []
                for cid in sample_ids:
                    cobj = chunk_map[cid]
                    words = set(cobj.text.lower().split())
                    overlap = len(q_terms & words)
                    toks = self.token_counter.count(format_chunk_block(cobj))
                    scored_pool.append((overlap, toks, cid))
                scored_pool.sort(key=lambda t: t[0])
                low_overlap_pool = scored_pool[: max(n_pad * 6, 250)]
                available = list(low_overlap_pool)
                fallback_toks = (
                    int(sum(self.token_counter.count(format_chunk_block(c)) for c in hard_chunks) / len(hard_chunks))
                    if hard_chunks
                    else 160
                )
                natural_pads: List[ChunkRecord] = []
                for i in range(n_pad):
                    if not available:
                        break
                    target_toks = (
                        self.token_counter.count(format_chunk_block(chunk_map[replaced_ids[i]]))
                        if i < len(replaced_ids)
                        else fallback_toks
                    )
                    best_idx = min(
                        range(len(available)),
                        key=lambda j: (abs(available[j][1] - target_toks), available[j][0]),
                    )
                    _, _, chosen_cid = available.pop(best_idx)
                    natural_pads.append(chunk_map[chosen_cid])
                combined = hard_chunks + natural_pads
                rng.shuffle(combined)
                return combined

            # Default (max_hard_distractors=None): 0 hard distractors, pure low-overlap natural text
            sample_ids = distant_ids[: max(needed * 4, 300)]
            scored = []
            for cid in sample_ids:
                words = set(chunk_map[cid].text.lower().split())
                overlap = len(q_terms & words)
                scored.append((overlap, cid))
            scored.sort(key=lambda t: t[0])
            chosen = [chunk_map[cid] for _, cid in scored[:needed]]
            return chosen

        if distractor_mode == "neutral_filler":
            # Hold topical distractor count fixed at max_hard_distractors (default 8, matching 10-chunk load)
            # and replace each remaining hard negative slot (shuffled[n_hard:needed]) with an individually
            # token-matched neutral filler chunk so 40-neutral and 40-hard have equivalent token budgets.
            hard_cap = 8 if max_hard_distractors is None else max(0, int(max_hard_distractors))
            n_hard = min(needed, hard_cap, len(hard_pool_ids))
            shuffled = list(hard_pool_ids)
            rng.shuffle(shuffled)
            hard_chunks = [chunk_map[cid] for cid in shuffled[:n_hard]]
            replaced_ids = shuffled[n_hard:needed]
            n_filler = needed - len(hard_chunks)
            fallback_toks = (
                int(sum(self.token_counter.count(format_chunk_block(c)) for c in hard_chunks) / len(hard_chunks))
                if hard_chunks
                else 160
            )
            fillers = []
            for i in range(n_filler):
                if i < len(replaced_ids):
                    rep_chunk = chunk_map[replaced_ids[i]]
                    target_toks = self.token_counter.count(format_chunk_block(rep_chunk))
                    rep_id = rep_chunk.chunk_id
                else:
                    target_toks = fallback_toks
                    rep_id = None
                fillers.append(
                    self._build_neutral_filler_chunk(
                        case.case_id, i, target_toks, replaced_chunk_id=rep_id
                    )
                )
            combined = hard_chunks + fillers
            rng.shuffle(combined)
            return combined

        shuffled = list(hard_pool_ids)
        rng.shuffle(shuffled)
        return [chunk_map[cid] for cid in shuffled[:needed]]

    def _call_with_retry(
        self,
        messages: List[Dict[str, str]],
        *,
        config: ExperimentConfig,
    ) -> ProviderResponse:
        attempt = 0
        while True:
            if self._rate_limiter is not None:
                self._rate_limiter.acquire()
            try:
                return self.provider.generate(
                    messages,
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_output_tokens,
                )
            except ProviderError as exc:
                if exc.retryable and attempt < self.max_retries:
                    attempt += 1
                    retry_after = getattr(exc, "retry_after_seconds", None)
                    if isinstance(retry_after, (int, float)) and retry_after >= 0:
                        sleep_s = min(float(retry_after), 30.0)
                    else:
                        sleep_s = self.retry_backoff_seconds * (2 ** (attempt - 1))
                    time.sleep(sleep_s)
                    continue
                raise

    def _execute_single_condition(
        self,
        *,
        run_id: str,
        config: ExperimentConfig,
        case: BenchmarkCase,
        evidence_chunks: Sequence[ChunkRecord],
        distractor_chunks: Sequence[ChunkRecord],
        retrieved_chunks: Optional[Sequence[ChunkRecord]],
        strategy: str,
        context_length: int,
        requested_position: Optional[int],
        case_seed: int,
    ) -> TestCaseResult:
        strategy_res = build_context_for_strategy(
            strategy=strategy,
            evaluation_mode=config.evaluation_mode,
            evidence_chunks=evidence_chunks,
            distractor_chunks=distractor_chunks,
            retrieved_chunks=retrieved_chunks,
            requested_position=requested_position,
            seed=case_seed,
            edge_single_evidence_side=config.edge_single_evidence_side,
            token_counter=self.token_counter,
        )
        rendered = strategy_res.rendered
        retrieved_ids = [c.chunk_id for c in retrieved_chunks] if retrieved_chunks is not None else []
        rec_at_k = (
            retrieval_recall_at_k(retrieved_ids, case.evidence_ids)
            if config.evaluation_mode == "end_to_end_rag"
            else None
        )

        result_id = f"res_{uuid.uuid4().hex[:14]}"
        context_chunk_ids = [c.chunk_id for c in rendered.ordered_chunks]

        try:
            if strategy_res.pipeline_type == "hierarchical":
                return self._run_hierarchical(
                    result_id=result_id,
                    run_id=run_id,
                    config=config,
                    case=case,
                    strategy_name=strategy_res.strategy_name,
                    rendered_chunks=rendered.ordered_chunks,
                    rendered_text=rendered.context_text,
                    context_tokens=rendered.total_context_tokens,
                    requested_position=rendered.requested_position,
                    actual_position=rendered.actual_position,
                    evidence_positions=rendered.evidence_positions,
                    evidence_span=rendered.evidence_span,
                    context_chunk_ids=context_chunk_ids,
                    retrieved_ids=retrieved_ids,
                    rec_at_k=rec_at_k,
                    case_seed=case_seed,
                )

            messages = (
                build_closed_book_messages(case.question)
                if strategy_res.strategy_name == "closed_book"
                else build_qa_messages(case.question, rendered.context_text, prompt_template=config.prompt_template)
            )
            prov_resp = self._call_with_retry(messages, config=config)
            parsed = parse_qa_response(prov_resp.text)

            em = exact_match(parsed.answer, case.gold_answer, case.answer_aliases)
            f1 = token_f1(parsed.answer, case.gold_answer, case.answer_aliases)
            ev_prec, ev_rec = evidence_precision_recall(parsed.evidence_ids, case.evidence_ids)

            return TestCaseResult(
                result_id=result_id,
                run_id=run_id,
                case_id=case.case_id,
                provider=prov_resp.provider_name,
                model=prov_resp.model_name,
                model_version=prov_resp.model_version or self._active_model_digest,
                evaluation_mode=config.evaluation_mode,
                strategy=strategy_res.strategy_name,
                pipeline_type="single_pass",
                context_length_chunks=len(rendered.ordered_chunks),
                context_tokens=rendered.total_context_tokens,
                requested_position=rendered.requested_position,
                actual_position=rendered.actual_position,
                evidence_positions=list(rendered.evidence_positions),
                evidence_span=rendered.evidence_span,
                question_category=classify_question_category(case.question, case.gold_answer, case.metadata),
                question=case.question,
                predicted_answer=parsed.answer,
                gold_answer=case.gold_answer,
                answer_exact_match=em,
                answer_f1=f1,
                predicted_evidence_ids=parsed.evidence_ids,
                gold_evidence_ids=list(case.evidence_ids),
                evidence_precision=ev_prec,
                evidence_recall=ev_rec,
                retrieval_recall_at_k=rec_at_k,
                retrieved_chunk_ids=retrieved_ids,
                context_chunk_ids=context_chunk_ids,
                abstained=parsed.abstained,
                parse_status=parsed.parse_status,
                raw_response=prov_resp.text,
                rendered_context=rendered.context_text if config.store_rendered_context else None,
                prompt_tokens=prov_resp.prompt_tokens,
                completion_tokens=prov_resp.completion_tokens,
                total_tokens=prov_resp.total_tokens,
                model_calls=1,
                latency_ms=prov_resp.latency_ms,
                status="completed",
                seed=case_seed,
                metadata={"domain": case.domain, "difficulty": case.difficulty, "distractor_mode": config.distractor_mode, "max_hard_distractors": config.max_hard_distractors, "provider_meta": prov_resp.raw_metadata},
            )
        except ProviderError as exc:
            return TestCaseResult(
                result_id=result_id,
                run_id=run_id,
                case_id=case.case_id,
                provider=config.provider,
                model=config.model,
                evaluation_mode=config.evaluation_mode,
                strategy=strategy_res.strategy_name,
                pipeline_type=strategy_res.pipeline_type,
                context_length_chunks=len(rendered.ordered_chunks),
                context_tokens=rendered.total_context_tokens,
                requested_position=rendered.requested_position,
                actual_position=rendered.actual_position,
                evidence_positions=list(rendered.evidence_positions),
                evidence_span=rendered.evidence_span,
                question_category=classify_question_category(case.question, case.gold_answer, case.metadata),
                question=case.question,
                gold_answer=case.gold_answer,
                gold_evidence_ids=list(case.evidence_ids),
                retrieval_recall_at_k=rec_at_k,
                retrieved_chunk_ids=retrieved_ids,
                context_chunk_ids=context_chunk_ids,
                parse_status="provider_error",
                rendered_context=rendered.context_text if config.store_rendered_context else None,
                status="error",
                error_type=exc.error_type,
                error_message=sanitize_error_message(str(exc)),
                seed=case_seed,
                metadata={"domain": case.domain, "difficulty": case.difficulty},
            )
        except Exception as exc:
            return TestCaseResult(
                result_id=result_id,
                run_id=run_id,
                case_id=case.case_id,
                provider=config.provider,
                model=config.model,
                evaluation_mode=config.evaluation_mode,
                strategy=strategy_res.strategy_name,
                pipeline_type=strategy_res.pipeline_type,
                context_length_chunks=len(rendered.ordered_chunks),
                context_tokens=rendered.total_context_tokens,
                requested_position=rendered.requested_position,
                actual_position=rendered.actual_position,
                evidence_positions=list(rendered.evidence_positions),
                evidence_span=rendered.evidence_span,
                question_category=classify_question_category(case.question, case.gold_answer, case.metadata),
                question=case.question,
                gold_answer=case.gold_answer,
                gold_evidence_ids=list(case.evidence_ids),
                retrieval_recall_at_k=rec_at_k,
                retrieved_chunk_ids=retrieved_ids,
                context_chunk_ids=context_chunk_ids,
                parse_status="provider_error",
                status="error",
                error_type="unexpected_error",
                error_message=sanitize_error_message(str(exc)),
                seed=case_seed,
                metadata={"domain": case.domain, "difficulty": case.difficulty},
            )

    def _run_hierarchical(
        self,
        *,
        result_id: str,
        run_id: str,
        config: ExperimentConfig,
        case: BenchmarkCase,
        strategy_name: str,
        rendered_chunks: Sequence[ChunkRecord],
        rendered_text: str,
        context_tokens: int,
        requested_position: Optional[int],
        actual_position: Optional[float],
        evidence_positions: Sequence[float] = (),
        evidence_span: Optional[float] = None,
        context_chunk_ids: List[str],
        retrieved_ids: List[str],
        rec_at_k: Optional[float],
        case_seed: int,
    ) -> TestCaseResult:
        """Two-stage hierarchical pipeline: group-wise extraction -> consolidated answering."""
        group_size = max(1, config.hierarchical_group_size)
        groups = [
            rendered_chunks[i : i + group_size]
            for i in range(0, len(rendered_chunks), group_size)
        ]

        extracted_blocks: List[str] = []
        total_prompt = 0
        total_completion = 0
        total_latency = 0.0
        model_calls = 0
        any_usage = False

        for grp in groups:
            grp_text = "\n\n".join(format_chunk_block(c) for c in grp)
            extract_msgs = build_hierarchical_extract_messages(case.question, grp_text)
            stage_resp = self._call_with_retry(extract_msgs, config=config)
            model_calls += 1
            total_latency += stage_resp.latency_ms
            if stage_resp.prompt_tokens is not None:
                any_usage = True
                total_prompt += stage_resp.prompt_tokens
            if stage_resp.completion_tokens is not None:
                any_usage = True
                total_completion += stage_resp.completion_tokens

            items = parse_hierarchical_extraction(stage_resp.text)
            for item in items:
                extracted_blocks.append(
                    f"[Chunk ID: {item['chunk_id']} | Stage: hierarchical_extract]\n{item['statement']}"
                )

        consolidated_context = (
            "\n\n".join(extracted_blocks)
            if extracted_blocks
            else "[Chunk ID: none]\nNo relevant evidence was extracted from the candidate groups."
        )
        final_msgs = build_qa_messages(case.question, consolidated_context, prompt_template=config.prompt_template)
        final_resp = self._call_with_retry(final_msgs, config=config)
        model_calls += 1
        total_latency += final_resp.latency_ms
        if final_resp.prompt_tokens is not None:
            any_usage = True
            total_prompt += final_resp.prompt_tokens
        if final_resp.completion_tokens is not None:
            any_usage = True
            total_completion += final_resp.completion_tokens

        parsed = parse_qa_response(final_resp.text)
        em = exact_match(parsed.answer, case.gold_answer, case.answer_aliases)
        f1 = token_f1(parsed.answer, case.gold_answer, case.answer_aliases)
        ev_prec, ev_rec = evidence_precision_recall(parsed.evidence_ids, case.evidence_ids)

        return TestCaseResult(
            result_id=result_id,
            run_id=run_id,
            case_id=case.case_id,
            provider=final_resp.provider_name,
            model=final_resp.model_name,
            model_version=final_resp.model_version or self._active_model_digest,
            evaluation_mode=config.evaluation_mode,
            strategy=strategy_name,
            pipeline_type="hierarchical",
            context_length_chunks=len(rendered_chunks),
            context_tokens=context_tokens,
            requested_position=requested_position,
            actual_position=actual_position,
            evidence_positions=list(evidence_positions),
            evidence_span=evidence_span,
            question_category=classify_question_category(case.question, case.gold_answer, case.metadata),
            question=case.question,
            predicted_answer=parsed.answer,
            gold_answer=case.gold_answer,
            answer_exact_match=em,
            answer_f1=f1,
            predicted_evidence_ids=parsed.evidence_ids,
            gold_evidence_ids=list(case.evidence_ids),
            evidence_precision=ev_prec,
            evidence_recall=ev_rec,
            retrieval_recall_at_k=rec_at_k,
            retrieved_chunk_ids=retrieved_ids,
            context_chunk_ids=context_chunk_ids,
            abstained=parsed.abstained,
            parse_status=parsed.parse_status,
            raw_response=final_resp.text,
            rendered_context=consolidated_context if config.store_rendered_context else None,
            prompt_tokens=total_prompt if any_usage else None,
            completion_tokens=total_completion if any_usage else None,
            total_tokens=(total_prompt + total_completion) if any_usage else None,
            model_calls=model_calls,
            latency_ms=round(total_latency, 2),
            status="completed",
            seed=case_seed,
            metadata={
                "domain": case.domain,
                "difficulty": case.difficulty,
                "hierarchical_groups": len(groups),
                "extracted_statements": len(extracted_blocks),
            },
        )
