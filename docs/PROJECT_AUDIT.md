# PositionScope AI — Repository Implementation Audit

**Audit Date:** 2026-12-08 (`v0.25.0`)  
**Audit Scope:** Static AST inventory, SQLite WAL schema audit, dependency review, CI gate verification, and empirical feature verification of `positionscope-ai/`.

---

## 1. Repository Inventory (Measured)

| Metric | Measured Value | Method |
|---|---|---|
| Total Python application files (`app.py`, `pages/`, `src/`) | `57` (`49` in `src/`, `7` in `pages/`, `1` `app.py`) | AST filesystem scan |
| Reproducible experiment & analysis scripts (`scripts/`) | `16` | Filesystem scan |
| Total application source lines (including blank/comments) | `10,082` | Line count |
| Non-blank, non-comment application source lines | `8,866` | Line count |
| Classes in application source | `41` | Python `ast` |
| Functions / methods in application source | `226` | Python `ast` |
| Test files (`tests/`) | `25` (`3,294` lines, `87` test functions) | Python `ast` |
| Measured branch coverage (`pytest --cov-branch`) | `86.07%` (`3,421` stmts / `988` branches; CI gate `>= 80%`) | `pytest-cov` (Python `3.13.5`) |
| SQLite tables / indexes | `8` tables / `8` indexes (WAL mode) | `database.py` schema audit |
| Core runtime dependencies (`requirements.txt`) | `11` (`0` CVEs via `pip-audit`) | `requirements.txt` + `pip-audit` |
| Containerization, CI & License | `Dockerfile`, `Makefile`, `.github/workflows/ci.yml`, `LICENSE` (MIT), `CITATION.cff` | Filesystem inspection |

---

## 2. Feature Implementation Matrix

| Feature Area | Status | Evidence in Repository | Notes |
|---|---|---|---|
| Controlled / Oracle-Context Mode (Mode A) | **VERIFIED** | `src/positionscope/experiments/runner.py`, `context/positioner.py` | Holds gold evidence and base-8 hard negatives bit-for-bit identical across `10 -> 40` neutral/hard sweeps (`0.09%` `cl100k` parity, identical SHA-256 prompt manifests). |
| Token-Aware Placement & Actual Position Measurement | **VERIFIED** | `src/positionscope/context/positioner.py` | $O(N)$ prefix-sum slot search (`tiktoken_cl100k_base` with regex fallback); stores `requested_position` and `actual_position`. |
| Prompt Templates (6 versioned templates) | **VERIFIED** | `src/positionscope/experiments/prompts.py` | `default` (`Q -> Context`), `json_q_after` (`Context -> Q`), `json_q_after_schema_before` (unconfounded query-only move), `json_q_sandwich`, `forced_answer`, `forced_answer_q_after`. |
| Context Strategies (5 total) | **VERIFIED** | `src/positionscope/context/strategies.py` | `baseline_order`, `oracle_relevance_first` / `relevance_first`, `balanced_edge`, `random_order`, `hierarchical`. |
| End-to-End RAG Mode (Mode B) | **VERIFIED** | `src/positionscope/retrieval/`, `scripts/analyze_optimal_k.py` | Evaluated across `k ∈ {2, 3, 5, 10, 20, 40}` (`n = 200`, `3,600` calls) with fixed-cohort `BothGold@k=10` and cross-model slope tests (`scripts/audit_v25_reviewer_fixes.py`). |
| BM25, TF-IDF, Neural FAISS Dense, Hybrid RRF & Disk Cache | **VERIFIED** | `src/positionscope/retrieval/` (`bm25.py`, `dense.py`, `hybrid.py`, `reranker.py`, `cache.py`) | All 4 retrievers benchmarked on `10,000` HotpotQA passages (`n = 200` queries); persistent index caching under `storage/indexes/` verified (`1.7x` warm speedup). |
| Document Ingestion (PDF, DOCX, TXT) | **VERIFIED** | `src/positionscope/ingestion/extractors.py`, `tests/test_ingestion_formats.py` | Automated tests exercise PDF, DOCX, and TXT extraction paths. |
| Answer, Evidence, Position-Bias & Statistical Metrics | **VERIFIED** | `src/positionscope/evaluation/` | Primary + HotpotQA-standard article-stripping EM/F1, Recall@K, Evidence P/R, ceiling normalization, case-clustered bootstrap (`B = 10,000`), sign-flip & omnibus permutation (`R = 10,000`), Holm–Bonferroni, paired TOST (`±0.05`), Liang–Zeger GEE. |
| LLM Provider Abstraction (`Mock`, `Ollama`, `OpenAI-Compatible`) | **VERIFIED** | `src/positionscope/providers/`, `tests/test_providers_http.py` | `OllamaProvider` (with `/api/ps` GPU telemetry) verified across `28,950` local rows (`0.0%` provider errors); `OpenAICompatibleProvider` verified live; mocked HTTP unit tests in CI. |
| Concurrent Worker Execution & Crash Resume | **VERIFIED** | `src/positionscope/experiments/runner.py`, `tests/test_runner_concurrency_resume.py` | Supports `--workers` concurrent execution with SQLite WAL persistence (`160/160` 8-thread stress test intact) and automatic resume. |
| Streamlit 7-Page Workbench + CSV/JSON/PDF Exports | **VERIFIED** | `app.py`, `pages/1_Overview.py`..`7_Settings.py`, `reporting/` | Interactive dashboard and CSV/JSON/`fpdf2` PDF exporters verified on Windows Python `3.13.5`. |
| Docker, CI Pipeline & Citation Metadata | **VERIFIED** | `Dockerfile`, `.github/workflows/ci.yml`, `CITATION.cff`, `LICENSE` | GitHub Actions runs `ruff`, `mypy`, `pytest --cov-branch --cov-fail-under=80`, and `pip-audit`. |
| Multi-User Authentication / RBAC | **OUT OF SCOPE** | None | Single-user local research workbench by design. |

---

## 3. Mocked Components

- **`MockLLMProvider` (`src/positionscope/providers/mock.py`):** Deterministic offline provider used exclusively for CI/unit tests and offline pipeline verification. Reads only model-facing messages (never gold labels) and is explicitly flagged in UI banners, JSON exports (`"is_mock_output": true`), and PDF report headers. All empirical results in `README.md` and `docs/BENCHMARK_RESULTS.md` come strictly from live Ollama runs.

---

## 4. Known Technical Limitations

1. **CLI Test Coverage:** `src/positionscope/cli.py` is currently at `39%` branch coverage (exercised mainly via `scripts/` and interactive CLI); core library packages average `> 85%`.
2. **Fallback Tokenization Approximation:** Without optional `tiktoken`, token counts fall back to `regex_word_punct_fallback`, which approximates BPE subword counts; all reported empirical studies used `tiktoken_cl100k_base`.
3. **Single-User Local SQLite:** SQLite WAL is suited for reproducible local research runs, not multi-tenant web deployment without adding authentication and a client-server database.
4. **Hardware Telemetry Granularity:** Ollama `/api/ps` confirms `100%_gpu` residency of the reported loaded instance footprint at `context_length = 16384`, but per-layer KV-cache page allocation is not profiled via CUDA internal counters.
5. **Unexecuted Templates & Human Audit:** `json_q_sandwich` is implemented and unit-tested but not yet executed on GPU (`json_q_after_schema_before` verified on GPU across `gemma3:4b` and `llama3.2:3b`); `data/empirical_results/human_audit_150_blind.csv` awaits two-annotator labeling and Cohen's $\kappa$ scoring.
