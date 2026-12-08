"""SQLite database initialization and schema management."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    stored_path TEXT,
    extraction_method TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ready',
    chunk_size INTEGER NOT NULL DEFAULT 500,
    chunk_overlap INTEGER NOT NULL DEFAULT 75,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    character_count INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    source_document_id TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    page_number INTEGER,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    character_count INTEGER NOT NULL,
    token_count INTEGER,
    tokenization_method TEXT NOT NULL DEFAULT 'char_approx_4',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (source_document_id) REFERENCES documents(document_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(source_document_id);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT 'synthetic',
    seed INTEGER,
    case_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_chunks (
    dataset_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    PRIMARY KEY (dataset_id, chunk_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_dataset_chunks_ds ON dataset_chunks(dataset_id);

CREATE TABLE IF NOT EXISTS benchmark_cases (
    dataset_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    question TEXT NOT NULL,
    gold_answer TEXT NOT NULL,
    answer_aliases_json TEXT NOT NULL DEFAULT '[]',
    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    distractor_ids_json TEXT NOT NULL DEFAULT '[]',
    domain TEXT NOT NULL DEFAULT 'general',
    difficulty TEXT NOT NULL DEFAULT 'medium',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (dataset_id, case_id),
    FOREIGN KEY (dataset_id) REFERENCES datasets(dataset_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cases_dataset ON benchmark_cases(dataset_id);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    evaluation_mode TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_digest TEXT,
    model_metadata_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    total_planned INTEGER NOT NULL DEFAULT 0,
    completed_count INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    prompt_version TEXT NOT NULL DEFAULT 'v1.0',
    prompt_hash TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_dataset ON experiment_runs(dataset_id);
CREATE INDEX IF NOT EXISTS idx_runs_created ON experiment_runs(created_at);

CREATE TABLE IF NOT EXISTS experiment_configs (
    run_id TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS test_case_results (
    result_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT,
    evaluation_mode TEXT NOT NULL,
    strategy TEXT NOT NULL,
    pipeline_type TEXT NOT NULL DEFAULT 'single_pass',
    context_length_chunks INTEGER NOT NULL,
    context_tokens INTEGER NOT NULL,
    requested_position INTEGER,
    actual_position REAL,
    evidence_positions_json TEXT NOT NULL DEFAULT '[]',
    evidence_span REAL,
    question_category TEXT,
    question TEXT NOT NULL,
    predicted_answer TEXT NOT NULL DEFAULT '',
    gold_answer TEXT NOT NULL DEFAULT '',
    answer_exact_match REAL NOT NULL DEFAULT 0.0,
    answer_f1 REAL NOT NULL DEFAULT 0.0,
    predicted_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    gold_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    evidence_precision REAL,
    evidence_recall REAL,
    retrieval_recall_at_k REAL,
    retrieved_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    context_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
    abstained INTEGER NOT NULL DEFAULT 0,
    parse_status TEXT NOT NULL DEFAULT 'ok',
    raw_response TEXT,
    rendered_context TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    model_calls INTEGER NOT NULL DEFAULT 1,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'completed',
    error_type TEXT,
    error_message TEXT,
    seed INTEGER NOT NULL DEFAULT 42,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiment_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_results_run ON test_case_results(run_id);
CREATE INDEX IF NOT EXISTS idx_results_case ON test_case_results(case_id);
CREATE INDEX IF NOT EXISTS idx_results_strategy ON test_case_results(run_id, strategy);
"""


class Database:
    """Thin SQLite connection manager with WAL mode and foreign keys enabled."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.executescript(SCHEMA_SQL)
            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Safely add v9 telemetry columns to pre-existing SQLite databases."""
        migrations = {
            "experiment_runs": [
                ("model_digest", "TEXT"),
                ("model_metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
            ],
            "test_case_results": [
                ("evidence_positions_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("evidence_span", "REAL"),
                ("question_category", "TEXT"),
            ],
        }
        for table, cols in migrations.items():
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            for col_name, col_def in cols:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def};")

    def clear_all_data(self) -> None:
        """Delete all stored records. Caller must obtain explicit user confirmation."""
        with self.connect() as conn:
            for table in (
                "test_case_results",
                "experiment_configs",
                "experiment_runs",
                "benchmark_cases",
                "dataset_chunks",
                "datasets",
                "chunks",
                "documents",
            ):
                conn.execute(f"DELETE FROM {table};")
