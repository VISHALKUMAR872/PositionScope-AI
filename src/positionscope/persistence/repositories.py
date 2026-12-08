"""SQLite repository layer for documents, datasets, runs, and results."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from positionscope.persistence.database import Database
from positionscope.schemas import (
    BenchmarkCase,
    ChunkRecord,
    DatasetRecord,
    DocumentRecord,
    ExperimentRunRecord,
    TestCaseResult,
)


class Repository:
    """Data-access facade over PositionScope SQLite tables."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------
    def save_document(self, doc: DocumentRecord, chunks: List[ChunkRecord]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    document_id, filename, file_type, file_size_bytes, stored_path,
                    extraction_method, status, chunk_size, chunk_overlap,
                    chunk_count, character_count, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.document_id,
                    doc.filename,
                    doc.file_type,
                    doc.file_size_bytes,
                    doc.stored_path,
                    doc.extraction_method,
                    doc.status,
                    doc.chunk_size,
                    doc.chunk_overlap,
                    len(chunks),
                    doc.character_count,
                    json.dumps(doc.metadata),
                    doc.created_at,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE source_document_id = ?", (doc.document_id,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, source_document_id, source_filename, page_number,
                    chunk_index, text, character_count, token_count,
                    tokenization_method, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.source_document_id,
                        c.source_filename,
                        c.page_number,
                        c.chunk_index,
                        c.text,
                        c.character_count,
                        c.token_count,
                        c.tokenization_method,
                        json.dumps(c.metadata),
                    )
                    for c in chunks
                ],
            )

    def list_documents(self) -> List[DocumentRecord]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [self._row_to_document(r) for r in rows]

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_chunks_for_document(self, document_id: str) -> List[ChunkRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE source_document_id = ? ORDER BY chunk_index ASC",
                (document_id,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def list_all_chunks(self) -> List[ChunkRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks ORDER BY source_document_id, chunk_index ASC"
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def delete_document(self, document_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Datasets & Benchmark Cases
    # ------------------------------------------------------------------
    def save_dataset(
        self,
        dataset: DatasetRecord,
        cases: List[BenchmarkCase],
        chunk_ids: List[str],
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO datasets (
                    dataset_id, name, description, source_type, seed,
                    case_count, chunk_count, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset.dataset_id,
                    dataset.name,
                    dataset.description,
                    dataset.source_type,
                    dataset.seed,
                    len(cases),
                    len(chunk_ids),
                    json.dumps(dataset.metadata),
                    dataset.created_at,
                ),
            )
            conn.execute("DELETE FROM dataset_chunks WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                "INSERT OR IGNORE INTO dataset_chunks (dataset_id, chunk_id) VALUES (?, ?)",
                [(dataset.dataset_id, cid) for cid in chunk_ids],
            )
            conn.execute("DELETE FROM benchmark_cases WHERE dataset_id = ?", (dataset.dataset_id,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO benchmark_cases (
                    dataset_id, case_id, question, gold_answer, answer_aliases_json,
                    evidence_ids_json, distractor_ids_json, domain, difficulty, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        dataset.dataset_id,
                        case.case_id,
                        case.question,
                        case.gold_answer,
                        json.dumps(case.answer_aliases),
                        json.dumps(case.evidence_ids),
                        json.dumps(case.distractor_ids),
                        case.domain,
                        case.difficulty,
                        json.dumps(case.metadata),
                    )
                    for case in cases
                ],
            )

    def list_datasets(self) -> List[DatasetRecord]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        return [self._row_to_dataset(r) for r in rows]

    def get_dataset(self, dataset_id: str) -> Optional[DatasetRecord]:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)
            ).fetchone()
        return self._row_to_dataset(row) if row else None

    def get_cases_for_dataset(self, dataset_id: str) -> List[BenchmarkCase]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_cases WHERE dataset_id = ? ORDER BY case_id ASC",
                (dataset_id,),
            ).fetchall()
        return [self._row_to_case(r) for r in rows]

    def get_chunks_for_dataset(self, dataset_id: str) -> List[ChunkRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.* FROM chunks c
                INNER JOIN dataset_chunks dc ON c.chunk_id = dc.chunk_id
                WHERE dc.dataset_id = ?
                ORDER BY c.source_document_id, c.chunk_index ASC
                """,
                (dataset_id,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def delete_dataset(self, dataset_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM datasets WHERE dataset_id = ?", (dataset_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Experiment Runs & Incremental Test Case Results
    # ------------------------------------------------------------------
    def create_experiment_run(self, run: ExperimentRunRecord) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO experiment_runs (
                    run_id, experiment_name, dataset_id, evaluation_mode,
                    provider, model, model_digest, model_metadata_json,
                    status, total_planned, completed_count,
                    error_count, prompt_version, prompt_hash, created_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.experiment_name,
                    run.dataset_id,
                    run.evaluation_mode,
                    run.provider,
                    run.model,
                    run.model_digest,
                    json.dumps(run.model_metadata),
                    run.status,
                    run.total_planned,
                    run.completed_count,
                    run.error_count,
                    run.prompt_version,
                    run.prompt_hash,
                    run.created_at,
                    run.completed_at,
                ),
            )
            conn.execute(
                "INSERT INTO experiment_configs (run_id, config_json) VALUES (?, ?)",
                (run.run_id, json.dumps(run.config_json)),
            )

    def update_experiment_run(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        completed_count: Optional[int] = None,
        error_count: Optional[int] = None,
        completed_at: Optional[str] = None,
        model_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        updates: List[str] = []
        params: List[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if completed_count is not None:
            updates.append("completed_count = ?")
            params.append(completed_count)
        if error_count is not None:
            updates.append("error_count = ?")
            params.append(error_count)
        if completed_at is not None:
            updates.append("completed_at = ?")
            params.append(completed_at)
        if model_metadata is not None:
            updates.append("model_metadata_json = ?")
            params.append(json.dumps(model_metadata))
        if not updates:
            return
        params.append(run_id)
        with self.db.connect() as conn:
            conn.execute(
                f"UPDATE experiment_runs SET {', '.join(updates)} WHERE run_id = ?",
                tuple(params),
            )

    def save_test_case_result(self, result: TestCaseResult) -> None:
        """Persist a single test case result immediately upon completion."""
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO test_case_results (
                    result_id, run_id, case_id, provider, model, model_version,
                    evaluation_mode, strategy, pipeline_type, context_length_chunks,
                    context_tokens, requested_position, actual_position,
                    evidence_positions_json, evidence_span, question_category, question,
                    predicted_answer, gold_answer, answer_exact_match, answer_f1,
                    predicted_evidence_ids_json, gold_evidence_ids_json,
                    evidence_precision, evidence_recall, retrieval_recall_at_k,
                    retrieved_chunk_ids_json, context_chunk_ids_json, abstained,
                    parse_status, raw_response, rendered_context, prompt_tokens,
                    completion_tokens, total_tokens, model_calls, latency_ms,
                    status, error_type, error_message, seed, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.result_id,
                    result.run_id,
                    result.case_id,
                    result.provider,
                    result.model,
                    result.model_version,
                    result.evaluation_mode,
                    result.strategy,
                    result.pipeline_type,
                    result.context_length_chunks,
                    result.context_tokens,
                    result.requested_position,
                    result.actual_position,
                    json.dumps(result.evidence_positions),
                    result.evidence_span,
                    result.question_category,
                    result.question,
                    result.predicted_answer,
                    result.gold_answer,
                    result.answer_exact_match,
                    result.answer_f1,
                    json.dumps(result.predicted_evidence_ids),
                    json.dumps(result.gold_evidence_ids),
                    result.evidence_precision,
                    result.evidence_recall,
                    result.retrieval_recall_at_k,
                    json.dumps(result.retrieved_chunk_ids),
                    json.dumps(result.context_chunk_ids),
                    1 if result.abstained else 0,
                    result.parse_status,
                    result.raw_response,
                    result.rendered_context,
                    result.prompt_tokens,
                    result.completion_tokens,
                    result.total_tokens,
                    result.model_calls,
                    result.latency_ms,
                    result.status,
                    result.error_type,
                    result.error_message,
                    result.seed,
                    json.dumps(result.metadata),
                    result.created_at,
                ),
            )

    def list_experiment_runs(self) -> List[ExperimentRunRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, c.config_json
                FROM experiment_runs r
                LEFT JOIN experiment_configs c ON r.run_id = c.run_id
                ORDER BY r.created_at DESC
                """
            ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def get_experiment_run(self, run_id: str) -> Optional[ExperimentRunRecord]:
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT r.*, c.config_json
                FROM experiment_runs r
                LEFT JOIN experiment_configs c ON r.run_id = c.run_id
                WHERE r.run_id = ?
                """,
                (run_id,),
            ).fetchone()
        return self._row_to_run(row) if row else None

    def get_results_for_run(self, run_id: str, *, include_blobs: bool = True) -> List[TestCaseResult]:
        cols = (
            "*"
            if include_blobs
            else (
                "result_id, run_id, case_id, provider, model, model_version, evaluation_mode, "
                "strategy, pipeline_type, context_length_chunks, context_tokens, requested_position, "
                "actual_position, evidence_positions_json, evidence_span, question_category, question, predicted_answer, gold_answer, answer_exact_match, "
                "answer_f1, predicted_evidence_ids_json, gold_evidence_ids_json, evidence_precision, "
                "evidence_recall, retrieval_recall_at_k, retrieved_chunk_ids_json, context_chunk_ids_json, "
                "abstained, parse_status, NULL AS raw_response, NULL AS rendered_context, prompt_tokens, "
                "completion_tokens, total_tokens, model_calls, latency_ms, status, error_type, "
                "error_message, seed, metadata_json, created_at"
            )
        )
        with self.db.connect() as conn:
            rows = conn.execute(
                f"SELECT {cols} FROM test_case_results WHERE run_id = ? ORDER BY created_at ASC, result_id ASC",
                (run_id,),
            ).fetchall()
        return [self._row_to_result(r) for r in rows]

    def get_completed_condition_keys(self, run_id: str) -> set[tuple[str, str, int, Optional[int]]]:
        """Return (case_id, strategy, context_length_chunks, requested_position) for completed rows."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT case_id, strategy, context_length_chunks, requested_position
                FROM test_case_results
                WHERE run_id = ? AND status = 'completed'
                """,
                (run_id,),
            ).fetchall()
        return {
            (r["case_id"], r["strategy"], int(r["context_length_chunks"]), r["requested_position"])
            for r in rows
        }

    def delete_experiment_run(self, run_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM experiment_runs WHERE run_id = ?", (run_id,))
            return cur.rowcount > 0

    def get_dashboard_counts(self) -> Dict[str, int]:
        with self.db.connect() as conn:
            return {
                "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                "datasets": conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
                "runs": conn.execute("SELECT COUNT(*) FROM experiment_runs").fetchone()[0],
                "results": conn.execute("SELECT COUNT(*) FROM test_case_results").fetchone()[0],
            }

    # ------------------------------------------------------------------
    # Row Converters
    # ------------------------------------------------------------------
    @staticmethod
    def _row_to_document(row: Any) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            file_type=row["file_type"],
            file_size_bytes=row["file_size_bytes"],
            stored_path=row["stored_path"],
            extraction_method=row["extraction_method"],
            status=row["status"],
            chunk_size=row["chunk_size"],
            chunk_overlap=row["chunk_overlap"],
            chunk_count=row["chunk_count"],
            character_count=row["character_count"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_chunk(row: Any) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            source_document_id=row["source_document_id"],
            source_filename=row["source_filename"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            character_count=row["character_count"],
            token_count=row["token_count"],
            tokenization_method=row["tokenization_method"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_dataset(row: Any) -> DatasetRecord:
        return DatasetRecord(
            dataset_id=row["dataset_id"],
            name=row["name"],
            description=row["description"],
            source_type=row["source_type"],
            seed=row["seed"],
            case_count=row["case_count"],
            chunk_count=row["chunk_count"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_case(row: Any) -> BenchmarkCase:
        return BenchmarkCase(
            case_id=row["case_id"],
            dataset_id=row["dataset_id"],
            question=row["question"],
            gold_answer=row["gold_answer"],
            answer_aliases=json.loads(row["answer_aliases_json"] or "[]"),
            evidence_ids=json.loads(row["evidence_ids_json"] or "[]"),
            distractor_ids=json.loads(row["distractor_ids_json"] or "[]"),
            domain=row["domain"],
            difficulty=row["difficulty"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_run(row: Any) -> ExperimentRunRecord:
        return ExperimentRunRecord(
            run_id=row["run_id"],
            experiment_name=row["experiment_name"],
            dataset_id=row["dataset_id"],
            evaluation_mode=row["evaluation_mode"],
            provider=row["provider"],
            model=row["model"],
            model_digest=row["model_digest"] if "model_digest" in row.keys() else None,
            model_metadata=json.loads(row["model_metadata_json"] or "{}") if "model_metadata_json" in row.keys() else {},
            status=row["status"],
            total_planned=row["total_planned"],
            completed_count=row["completed_count"],
            error_count=row["error_count"],
            prompt_version=row["prompt_version"],
            prompt_hash=row["prompt_hash"],
            config_json=json.loads(row["config_json"] or "{}"),
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_result(row: Any) -> TestCaseResult:
        return TestCaseResult(
            result_id=row["result_id"],
            run_id=row["run_id"],
            case_id=row["case_id"],
            provider=row["provider"],
            model=row["model"],
            model_version=row["model_version"],
            evaluation_mode=row["evaluation_mode"],
            strategy=row["strategy"],
            pipeline_type=row["pipeline_type"],
            context_length_chunks=row["context_length_chunks"],
            context_tokens=row["context_tokens"],
            requested_position=row["requested_position"],
            actual_position=row["actual_position"],
            evidence_positions=json.loads(row["evidence_positions_json"] or "[]") if "evidence_positions_json" in row.keys() else [],
            evidence_span=row["evidence_span"] if "evidence_span" in row.keys() else None,
            question_category=row["question_category"] if "question_category" in row.keys() else None,
            question=row["question"],
            predicted_answer=row["predicted_answer"],
            gold_answer=row["gold_answer"],
            answer_exact_match=row["answer_exact_match"],
            answer_f1=row["answer_f1"],
            predicted_evidence_ids=json.loads(row["predicted_evidence_ids_json"] or "[]"),
            gold_evidence_ids=json.loads(row["gold_evidence_ids_json"] or "[]"),
            evidence_precision=row["evidence_precision"],
            evidence_recall=row["evidence_recall"],
            retrieval_recall_at_k=row["retrieval_recall_at_k"],
            retrieved_chunk_ids=json.loads(row["retrieved_chunk_ids_json"] or "[]"),
            context_chunk_ids=json.loads(row["context_chunk_ids_json"] or "[]"),
            abstained=bool(row["abstained"]),
            parse_status=row["parse_status"],
            raw_response=row["raw_response"],
            rendered_context=row["rendered_context"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            model_calls=row["model_calls"],
            latency_ms=row["latency_ms"],
            status=row["status"],
            error_type=row["error_type"],
            error_message=row["error_message"],
            seed=row["seed"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )
