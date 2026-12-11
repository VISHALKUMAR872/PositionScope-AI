## [0.34.0] - 2026-12-11

### Added
- **P0-3 Balanced 3x2 Length x Topicality Factorial (`v37_balanced_3x2_factorial.json`):** Completed all 6 cells (`{10, 20, 40}` x `{0-hard Pure Neutral, Topical Hard}`) on `gemma3:4b` (`hotpotqa_test`, `n = 100`), confirming additive length dilution (`-0.1881` F1) and topical distraction (`-0.0873` F1, `p_holm_9 <= 0.0009`) with null interaction (`-0.0090` F1, `p = 0.797`).
- **Final `v34` arXiv-Ready Preprint:** Updated 9-page PDF and source bundle integrating P0-1 through P0-4 across 89 compressed run logs.

## [0.33.0] - 2026-12-11

### Added
- **P0-4 Multi-Seed Non-Greedy Decoding Sensitivity (`v36_multiseed_decoding.json`):** Exposed `--temperature` in `scripts/run_empirical_study.py` and ran 3 seeds (`42, 101, 202`) at `temperature = 0.3` on `gemma3:4b` (`hotpotqa_test`, `40-hard`, `n = 50`, 1,500 calls, 0.0% errors). Pooled 3-seed gain is `+0.2773` EM (SD `0.0254`) / `+0.3352` F1 (SD `0.0072`, `p <= 0.0001`), exceeding greedy `temperature = 0.0` on the same 50 cases (`+0.0653` EM / `+0.1046` F1).

## [0.32.0] - 2026-12-11

### Added
- **P0-2 Prospective Confirmatory Study (`v34_confirmatory_n200.json`):** Preregistered `n = 200` zero-overlap HotpotQA validation study (`hotpotqa_confirm`, 6,000 calls, 0.0% errors) confirming 6/6 primary hypotheses (`p_holm_6 <= 0.0006`) across Llama-3.2-3B, Gemma-3-4B, and Qwen-3.5-4B.
- **P0-1 Full 2x2 Question x Schema Factorial (`v35_2x2_q_schema_factorial.json`):** Added `json_q_before_schema_after` template and completed all 4 factorial cells on `llama3.2:3b` and `gemma3:4b` (4,000 calls, 0.0% errors), confirming 4/4 schema main effects within `+-0.05` TOST and revealing a modest model-specific Q x S interaction on Llama (`-0.058` EM / `-0.0691` F1).

# PositionScope AI — Changelog & Engineering Hardening Summary

**Date:** 2026-12-01  
**Verified Test Result:** `36 passed in 4.52s` (0 warnings, Windows Python 3.13.5, `pytest 8.4.2`)

---

## Summary of Changes Implemented

### 1. Bounded Concurrency & Crash-Safe Resume
- **`src/positionscope/schemas/experiments.py`**: Added `max_workers: int = 1` (validated `1..8`) to `ExperimentConfig`.
- **`src/positionscope/experiments/runner.py`**:
  - Added bounded `ThreadPoolExecutor(max_workers=config.max_workers)` execution with a `threading.Lock` protecting incremental SQLite writes and deterministic order reconstruction.
  - Added `resume_run_id: Optional[str] = None` to `ExperimentRunner.run(...)` so interrupted or cancelled runs skip already-completed `(case_id, strategy, context_length_chunks, requested_position)` conditions.
- **`pages/4_Run_Experiments.py`**: Added a **Concurrent Workers (`1–8`)** slider.
- **`src/positionscope/persistence/repositories.py`**: Added `get_completed_condition_keys(run_id)`.

### 2. SQLite Performance Optimization
- **`src/positionscope/persistence/database.py`**: Enabled `PRAGMA journal_mode = WAL;` and `PRAGMA synchronous = NORMAL;` on database initialization.
- **`src/positionscope/persistence/repositories.py`**: Added `include_blobs: bool = True` to `get_results_for_run(...)` so analytics/summary reads can omit multi-KB `rendered_context` and `raw_response` columns (`include_blobs=False`).
- **Measured Impact:** 70-row read P50 latency dropped from **`14.77 ms` → `5.12 ms`** (~2.9× faster).

### 3. Persistent Corpus-Hash Retrieval Index Cache & Honest Naming
- **`src/positionscope/retrieval/cache.py`** *(new)*: Implemented `compute_corpus_hash(chunks)` and `load_or_build_index(...)` to persist and reload serialized BM25/TF-IDF indexes keyed by SHA-256 corpus hash.
- **`src/positionscope/retrieval/__init__.py`**, **`src/positionscope/schemas/experiments.py`**, **`pages/4_Run_Experiments.py`**:
  - Separated explicit `tfidf_cosine` ("TF-IDF Cosine — Deterministic Lexical Vector") from `dense` ("Neural Dense — SentenceTransformers + FAISS, fallback TF-IDF").
  - Wired `index_cache_dir` into `create_retriever(...)` and `ExperimentRunner`.
- **Measured Impact:** Cold index build `1.811 ms` → warm cache load **`0.637 ms`** (2.8× faster on 50 chunks).

### 4. Statistical Rigor (CI Suppression, Clustered Bootstrap & Holm-Bonferroni)
- **`src/positionscope/evaluation/stats.py`**, **`src/positionscope/evaluation/__init__.py`**:
  - Enforced `MIN_CI_SAMPLE_SIZE = 10` in `bootstrap_mean_ci(...)` to suppress degenerate intervals like `[1.000, 1.000]` on tiny smoke tests.
  - Added `clustered_bootstrap_mean_ci(...)` for case-level clustered resampling.
  - Added `holm_bonferroni(p_values)` for step-down multiple-comparison p-value adjustment.
- **`src/positionscope/reporting/pdf_report.py`** & **`pages/6_Compare.py`**: Updated UI and PDF report rendering to display `"Suppressed (n < 10)"` whenever sample size is below threshold.

### 5. Expanded Automated Test Suite (+11 Tests: 25 → 36)
- **`tests/test_providers_http.py`** *(new)*: Mocked HTTP unit tests for `OllamaProvider` and `OpenAICompatibleProvider` covering `200`, `401`, `404`, `429`, `500/503`, `Timeout`, `ConnectionError`, malformed JSON, missing `choices`, `check_health`, and `list_models`.
- **`tests/test_ingestion_formats.py`** *(new)*: Real `.pdf` (`fpdf2` fixture) and `.docx` (`python-docx` fixture with tables) extraction/chunking tests plus upload path-traversal, extension, and size-limit checks.
- **`tests/test_runner_concurrency_resume.py`** *(new)*: Verified `max_workers=4` produces hash-identical results to sequential `max_workers=1`, kill-and-resume skips completed conditions (executing only remaining 5/8 calls), index cache hits, CI suppression below `n=10`, clustered bootstrap, and Holm-Bonferroni.
- **`tests/test_enhancements.py`**: Updated small-array unit test to pass `min_samples=5`.
- **Measured Coverage Impact (`trace.Trace`):**
  - `providers` package: `28.1%` → **`71.4%`**
  - `ingestion` package: `50.0%` → **`75.0%`**
  - Overall non-UI runtime statement coverage: `55.27%` → **`62.01%`**

### 6. CI/CD, Containerization, License & Dependency Hygiene
- **`.github/workflows/ci.yml`** *(new)*: GitHub Actions workflow across Python `3.11` and `3.13` running `ruff check`, `mypy`, `pytest --cov=positionscope --cov-branch --cov-fail-under=70`, and `pip-audit`.
- **`Dockerfile`** *(new)*: Production-clean `python:3.11-slim` container with healthcheck for Streamlit on port `8501`.
- **`LICENSE`** *(new)*: MIT License added.
- **`requirements.txt`**: Removed unused `rank-bm25` and `httpx` dependencies.

### 7. Audit-Backed Engineering Documentation
- **`README.md`**, **`docs/PROJECT_AUDIT.md`**, **`docs/BENCHMARK_RESULTS.md`**, **`docs/ARCHITECTURE.md`**, **`docs/TEST_REPORT.md`**: Generated full audit-backed documentation with Mermaid diagrams, verified metrics, and explicit implementation status labels.

---

## Remaining Empirical Work (Outside Codebase)
1. **Large-Scale Position-Bias Study:** Execute `≥200` cases across `5` position bins and `≥20`-chunk (`≥3k`-token) contexts on `2+` real models (e.g., local Ollama + hosted API) using `max_workers` and resume support.
2. **Hard Retrieval Corpus:** Import a noisy public QA/retrieval subset (e.g., BEIR or Natural Questions with hard negatives) to benchmark non-saturated BM25 vs. neural embeddings vs. hybrid + reranker performance.
