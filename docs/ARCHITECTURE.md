# PositionScope AI — System Architecture

PositionScope AI is a modular monolithic Python application designed for experimental reproducibility. UI rendering (Streamlit) is strictly decoupled from domain logic (`src/positionscope/`), which in turn depends on pluggable infrastructure adapters (`providers/`, `persistence/`).

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (Streamlit Multi-Page App)"]
        APP["app.py (Entry & Summary)"]
        P1["1_Overview.py"]
        P2["2_Documents.py"]
        P3["3_Datasets.py"]
        P4["4_Run_Experiments.py"]
        P5["5_Results.py"]
        P6["6_Compare.py"]
        P7["7_Settings.py"]
    end

    subgraph CORE["Application & Experimental Engine (src/positionscope/)"]
        ING["ingestion (extractors, chunker)"]
        DS["datasets (synthetic, importer, validator)"]
        RET["retrieval (bm25, dense, hybrid, reranker, cache)"]
        CTX["context (token_counter, positioner, strategies)"]
        EXP["experiments (prompts, parser, planner, runner)"]
        EVAL["evaluation (answer, evidence, position, stats)"]
        REP["reporting (charts, exports, pdf_report)"]
    end

    subgraph INFRA["Infrastructure Layer"]
        PROV["providers (Mock, Ollama, OpenAI-Compatible)"]
        DB["persistence (SQLite Database & Repository)"]
        FS["Local Storage (storage/uploads, storage/indexes, positionscope.db)"]
    end

    UI --> CORE
    EXP --> RET
    EXP --> CTX
    EXP --> EVAL
    EXP --> PROV
    CORE --> DB
    ING --> FS
    DB --> FS
```

---

## 2. Evaluation Pipeline & Dual-Mode Execution Flow

```mermaid
flowchart LR
    CFG["ExperimentConfig (Validated)"] --> PLAN["plan_experiment()"]
    PLAN -->|"Invalid"| ERR["Reject with Validation Errors"]
    PLAN -->|"Valid"| MODE{"evaluation_mode"}

    MODE -->|"Mode A: controlled_oracle"| DIST["Fixed Deterministic Distractors per (case_id, ctx_len, seed)"]
    DIST --> STRAT_A["Context Strategy (baseline_order / oracle_relevance_first / balanced_edge / random_order / hierarchical)"]

    MODE -->|"Mode B: end_to_end_rag"| RET["Retriever (BM25 / Dense / Hybrid RRF)"]
    RET --> RR{"use_reranker?"}
    RR -->|"Yes"| RERANK["PassageReranker"]
    RR -->|"No"| STRAT_B["Context Strategy (no gold labels used)"]
    RERANK --> STRAT_B

    STRAT_A --> MEAS["render_and_measure_context() -> actual_position"]
    STRAT_B --> MEAS
    MEAS --> PIPE{"pipeline_type"}

    PIPE -->|"single_pass"| CALL1["1x LLMProvider.generate() (Prompt v1.1)"]
    PIPE -->|"hierarchical"| CALLN["N Group Extract Calls -> 1 Final Synthesis Call"]

    CALL1 --> PARSE["parse_qa_response() (strict -> fenced -> parse_error)"]
    CALLN --> PARSE
    PARSE --> SCORE["Score EM, Token F1, Evidence P/R, Recall@K"]
    SCORE --> SAVE["Incremental repo.save_test_case_result() -> SQLite"]
```

---

## 3. Database Schema (Entity-Relationship Diagram)

Implemented in `src/positionscope/persistence/database.py` with `PRAGMA foreign_keys = ON` and 8 indexes.

```mermaid
erDiagram
    documents ||--o{ chunks : "source_document_id (CASCADE)"
    datasets ||--o{ dataset_chunks : "dataset_id (CASCADE)"
    chunks ||--o{ dataset_chunks : "chunk_id (CASCADE)"
    datasets ||--o{ benchmark_cases : "dataset_id (CASCADE)"
    experiment_runs ||--|| experiment_configs : "run_id (CASCADE)"
    experiment_runs ||--o{ test_case_results : "run_id (CASCADE)"

    documents {
        TEXT document_id PK
        TEXT filename
        TEXT file_type
        INTEGER chunk_count
        TEXT extraction_method
        TEXT created_at
    }
    chunks {
        TEXT chunk_id PK
        TEXT source_document_id FK
        INTEGER page_number
        INTEGER chunk_index
        TEXT text
        INTEGER token_count
    }
    datasets {
        TEXT dataset_id PK
        TEXT name
        TEXT source_type
        INTEGER seed
        INTEGER case_count
    }
    benchmark_cases {
        TEXT dataset_id PK
        TEXT case_id PK
        TEXT question
        TEXT gold_answer
        TEXT evidence_ids_json
    }
    experiment_runs {
        TEXT run_id PK
        TEXT experiment_name
        TEXT dataset_id
        TEXT evaluation_mode
        TEXT provider
        TEXT model
        TEXT status
        TEXT prompt_version
        TEXT prompt_hash
    }
    test_case_results {
        TEXT result_id PK
        TEXT run_id FK
        TEXT case_id
        TEXT strategy
        TEXT pipeline_type
        INTEGER requested_position
        REAL actual_position
        REAL answer_exact_match
        REAL answer_f1
        REAL retrieval_recall_at_k
        TEXT parse_status
        TEXT status
    }
```

---

## 4. Provider Request & Error-Handling Lifecycle

```mermaid
sequenceDiagram
    participant Runner as ExperimentRunner
    participant Prov as LLMProvider (Ollama / OpenAI-Compat / Mock)
    participant Parser as parse_qa_response
    participant DB as SQLite Repository

    Runner->>Prov: generate(messages, model, temperature, max_tokens)
    alt Transient Error (Timeout / 429 / 5xx)
        Prov-->>Runner: ProviderError(retryable=True)
        Runner->>Prov: Retry with exponential backoff (max_retries=2)
    else Non-Retryable Error (401 / 404 / 410 / Malformed)
        Prov-->>Runner: ProviderError(retryable=False)
        Runner->>DB: Save TestCaseResult(status="error", sanitized error_message)
    else HTTP 200 OK
        Prov-->>Runner: ProviderResponse(text, usage, latency_ms)
        Runner->>Parser: Strict JSON -> Markdown Fence Fallback
        Parser-->>Runner: ParsedQAResponse(ok | fenced_ok | parse_error)
        Runner->>DB: Save TestCaseResult immediately
    end
```

---

## 5. Key Architectural Decisions & Trade-Offs

| Decision | Choice Made | Alternatives Considered | Rationale & Trade-Off |
|---|---|---|---|
| **Monolith vs. Microservices** | Single modular Python package + Streamlit UI | FastAPI + React + Postgres + Celery | Eliminates operational overhead for a local research workbench; trades away multi-tenant web scalability. |
| **Persistence Engine** | Python stdlib `sqlite3` + explicit SQL repositories | SQLAlchemy / PostgreSQL | Zero ORM version friction across Python 3.11–3.13, instant file portability, incremental durability; single-writer concurrency only. |
| **Evidence Positioning** | Exact $O(N)$ prefix-sum token-midpoint search | Naive chunk-index placement | Guarantees closest achievable token position even when chunk lengths vary drastically; stores actual measured fraction. |
| **Retrieval Fallback** | Pure-Python Okapi BM25 + TF-IDF cosine + optional SentenceTransformers/FAISS | Mandatory PyTorch/FAISS install | Keeps setup fast (~5s install) and offline-testable while supporting neural embeddings when installed. |
| **Execution Concurrency** | Bounded thread-pool workers (`--workers`) + SQLite WAL + crash resume | Unbounded `asyncio` | Balances local GPU/API throughput with deterministic result ordering and crash-safe persistence (`160/160` 8-thread WAL stress test). |
| **Schema Validation** | Pydantic v1/v2 `CompatModel` + conditional `@field_validator` | Hard-locking to Pydantic v1 or v2 | Runs cleanly on both Pydantic `1.10.x` and `2.x` with zero deprecation warnings on v2. |
