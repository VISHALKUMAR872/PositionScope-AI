# PositionScope AI — Repository Implementation Audit

**Audit Date:** 2026-12-01  
**Audit Scope:** Full static AST inspection, SQLite schema audit, dependency review, test execution, and security control verification of `positionscope-ai/`.  
**Source Code Policy:** No application source files were modified during this audit.

---

## 1. Repository Inventory (Measured)

| Metric | Measured Value | Method |
|---|---|---|
| Total Python source files (`app.py`, `pages/`, `src/`) | `56` (48 in `src/`, 7 in `pages/`, 1 `app.py`) | AST filesystem scan |
| Total source lines (including blank/comments) | `7,360` | Line count |
| Non-blank, non-comment source lines | `6,416` | Line count |
| Classes in source | `39` | Python `ast` |
| Functions / methods in source | `168` | Python `ast` |
| Test files (`tests/`) | `8` (`788` lines, `25` test methods) | Python `ast` |
| SQLite tables / indexes | `8` tables / `8` indexes | `database.py` schema audit |
| Pinned runtime dependencies (`requirements.txt`) | `13` | `requirements.txt` inspection |
| HTTP/REST backend server endpoints | `0` (Streamlit monolithic app; outbound HTTP client only) | Codebase inspection |
| Dockerfile / docker-compose / CI workflows | `0` (`NOT PRESENT`) | Filesystem inspection |
| `LICENSE` file | `None` (`NOT ESTABLISHED`) | Filesystem inspection |

---

## 2. Feature Implementation Matrix

| Feature Area | Status | Evidence in Repository | Notes / Gaps |
|---|---|---|---|
| Controlled / Oracle-Context Mode (Mode A) | **IMPLEMENTED** | `src/positionscope/experiments/runner.py`, `context/positioner.py` | Holds question, gold evidence, distractors, and distractor order fixed across `0/25/50/75/100%` bins. |
| Token-Aware Placement & Actual Position Measurement | **IMPLEMENTED** | `src/positionscope/context/positioner.py` | $O(N)$ prefix-sum slot search; stores both `requested_position` and `actual_position`. |
| Context Strategies (5 total) | **IMPLEMENTED** | `src/positionscope/context/strategies.py` | `baseline_order`, `oracle_relevance_first`/`relevance_first`, `balanced_edge`, `random_order`, `hierarchical`. |
| End-to-End RAG Mode (Mode B) | **IMPLEMENTED** | `src/positionscope/retrieval/`, `experiments/runner.py` | Separates retrieval (`Recall@K`) from generation failures (`evidence_metrics.py`). |
| BM25 Lexical Retrieval | **IMPLEMENTED** | `src/positionscope/retrieval/bm25.py` | Pure-Python Okapi BM25 with stable `chunk_id` tie-breaking. |
| Dense & Hybrid Retrieval + Reranker | **PARTIALLY IMPLEMENTED** | `retrieval/dense.py`, `retrieval/hybrid.py`, `retrieval/reranker.py` | Deterministic TF-IDF cosine + RRF + lexical reranker work out of the box; optional `sentence-transformers` + `faiss-cpu` neural path is wired (`prefer_neural=True`) but not enabled by default in UI or tested with neural weights (`NOT VERIFIED`). |
| Document Ingestion (PDF, DOCX, TXT) | **IMPLEMENTED** | `src/positionscope/ingestion/extractors.py`, `chunker.py` | `pypdf` (or optional `PyMuPDF`), `python-docx`, UTF-8/latin-1 TXT; PDF & DOCX paths are implemented but automated tests currently exercise TXT only. |
| Built-in Synthetic Benchmarks (Single & Multi-Evidence) | **IMPLEMENTED** | `src/positionscope/datasets/synthetic.py` | `synthetic_v1` (30 cases, 50 chunks) and `synthetic_multi_v1` (5 two-evidence cases, 50 chunks). |
| Custom JSONL/CSV Import & Manual QA Builder | **IMPLEMENTED** | `datasets/importer.py`, `datasets/validator.py`, `pages/3_Datasets.py` | Row-level validation errors; never silently drops invalid rows. |
| LLM Provider Abstraction (`Mock`, `Ollama`, `OpenAI-Compatible`) | **IMPLEMENTED** | `src/positionscope/providers/` | `MockLLMProvider` and `OpenAICompatibleProvider` (NVIDIA NIM) verified live; `OllamaProvider` implemented and compile-checked, live local Ollama server run `NOT VERIFIED`. |
| Answer, Evidence, Position-Bias & Statistical Metrics | **IMPLEMENTED** | `src/positionscope/evaluation/` | EM, Token F1, Recall@K, Evidence P/R, Edge-to-Middle Gap, Position Range, 95% Bootstrap CIs, Exact McNemar, Paired Permutation test. |
| SQLite Incremental Persistence | **IMPLEMENTED** | `src/positionscope/persistence/database.py`, `repositories.py` | Persists each `TestCaseResult` immediately upon completion. |
| Streamlit 7-Page Workbench + Plotly Charts | **IMPLEMENTED** | `app.py`, `pages/1_Overview.py`..`7_Settings.py`, `reporting/charts.py` | Verified live on Windows Python 3.13.5. |
| CSV, JSON, and PDF Experiment Exports | **IMPLEMENTED** | `src/positionscope/reporting/exports.py`, `pdf_report.py` | CSV, JSON bundle, and `fpdf2` PDF report verified on live runs. |
| Multi-User Authentication / RBAC | **PLANNED** | None | Not implemented; intended for single-user local research workbench. |
| Containerization (Docker) & CI Pipeline | **PLANNED** | None | No `Dockerfile` or `.github/workflows` present. |
| Async / Concurrent API Execution | **PLANNED** | `experiments/runner.py` | Sequential execution only by design to avoid unbounded API concurrency. |

---

## 3. Mocked Components

- **`MockLLMProvider` (`src/positionscope/providers/mock.py`):** Deterministic offline provider used for CI/unit tests and workflow verification. Reads only model-facing messages (never gold labels) and optionally simulates a U-shaped mid-context miss curve (`simulate_position_bias=True`). Explicitly flagged in UI warning banners, JSON exports (`"is_mock_output": true`), and PDF report headers.

---

## 4. Technical Limitations & Architectural Weaknesses

1. **Sequential Execution Bottleneck:** `ExperimentRunner.run()` executes model calls sequentially. On slow hosted endpoints (e.g., 25–35s median latency on `mistralai/mistral-large-4-1t-a52b`), a 100-call sweep takes ~45–60 minutes.
2. **No Persistent Vector Index Caching:** `BM25Retriever`, `DenseRetriever`, and `HybridRetriever` rebuild in-memory indexes per run. While sub-millisecond on 50 chunks, this will not scale to 100k+ chunks without on-disk index persistence (`storage/indexes/` is currently unused).
3. **HTTP Adapter Test Coverage Gap:** `providers/ollama.py` and `providers/openai_compatible.py` lack mocked `requests` unit tests (`providers` package statement coverage is `28.1%`).
4. **PDF/DOCX Extractor Test Coverage Gap:** Automated integration tests cover TXT ingestion; binary PDF and DOCX extraction paths are implemented but not exercised in `tests/`.
5. **Fallback Tokenization Approximation:** Without optional `tiktoken`, token counts use `regex_word_punct_fallback`, which approximates BPE subword counts and may diverge slightly from model-specific tokenizers.
6. **Single-User Local SQLite:** SQLite without authentication or tenant isolation is unsuitable for multi-user public deployment without adding auth, CSRF/session hardening, and a client-server database.
7. **Unused Dependency Listed in `requirements.txt`:** `rank-bm25` and `httpx` are listed in `requirements.txt`, while the implementation uses a custom pure-Python Okapi BM25 (`retrieval/bm25.py`) and `requests` (`providers/ollama.py`, `providers/openai_compatible.py`).
