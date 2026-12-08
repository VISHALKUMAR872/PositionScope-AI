# PositionScope AI — Test Execution & Coverage Report

**Last Verified:** 2026-12-01  
**Test Suite:** 8 test modules, 25 automated tests (`unittest` + `pytest` compatible)

---

## 1. Test Execution Summary

| Environment | Command | Total | Passed | Failed | Skipped | Warnings | Duration |
|---|---|---:|---:|---:|---:|---:|---:|
| **Windows 11 / Python 3.13.5** | `pytest -v` (`pytest 8.4.2`) | 25 | **25** | 0 | 0 | **0** | `2.40s` |
| **Linux / Python 3.11.2** | `PYTHONPATH=src python3 -m unittest discover -s tests -v` | 25 | **25** | 0 | 0 | 0 (code) | `0.173s` (`1.009s` under `trace`) |

*(Note: Test pass rate is `100%` (25/25), which is distinct from statement code coverage reported below.)*

---

## 2. Test Modules & Scope

| Test File | Tests | Category | Verified Behaviors |
|---|---:|---|---|
| `tests/test_positioner.py` | 3 | Unit | Monotonic 0–100% placement, fixed distractor preservation, unequal chunk-length token-aware placement, invalid-position rejection |
| `tests/test_metrics.py` | 4 | Unit | EM normalization & aliases, Token F1 overlap & empty edge cases, Recall@K & Evidence P/R zero-denominator conventions, Edge-to-Middle Gap & Position Range |
| `tests/test_dataset_validation.py` | 3 | Unit | Unknown evidence IDs, duplicate `case_id`s, impossible context lengths, JSONL/CSV row-level errors without silent drops |
| `tests/test_context_strategies.py` | 5 | Unit | `oracle_relevance_first`, `balanced_edge` (multi-evidence & single-evidence), deterministic `random_order`, `hierarchical` pipeline tagging |
| `tests/test_provider_parsing.py` | 5 | Unit / Security | Strict JSON, Markdown-fenced JSON, malformed output (`parse_error` without fabrication), secret redaction, prompt-injection system guard |
| `tests/test_experiment_persistence.py` | 1 | Integration | Incremental SQLite persistence across simulated restart + per-call error isolation (`fail_on_call_indices={2}`) |
| `tests/test_integration.py` | 1 | End-to-End | TXT ingestion → chunking → JSONL import → controlled + hierarchical run → Mode B BM25 RAG run → CSV/JSON export validation |
| `tests/test_enhancements.py` | 3 | Unit / Integration | Dense + Hybrid RRF + Reranker retrieval, 2-evidence benchmark + Mode B run + `fpdf2` PDF generation, Bootstrap CI + Exact McNemar + Paired Permutation test |

---

## 3. Statement Code Coverage (Measured via Python `trace.Trace`)

Measured during execution of all 25 tests in Env A (`Python 3.11.2`). Because Python `unittest` discovers and imports test targets prior to `tracer.runfunc()`, module-level class/field definitions (especially in `schemas/`) are already executed before tracing starts; package figures therefore represent runtime execution coverage during test bodies.

| Package (`src/positionscope/`) | Runtime Statement Coverage | Notes |
|---|---:|---|
| `evaluation` | `73.7%` | Core EM, F1, position-bias, and paired stats covered |
| `datasets` | `72.5%` | Synthetic, multi-evidence, importer, and validator covered |
| `experiments` | `72.1%` | Prompts, parser, planner, and controlled/RAG/hierarchical runner covered |
| `context` | `70.3%` | Token counter, positioner, and all 5 strategies covered |
| `retrieval` | `69.1%` | BM25, TF-IDF Dense, Hybrid RRF, and Reranker covered; neural FAISS branch untested |
| `reporting` | `67.5%` | CSV, JSON, and PDF report covered; Plotly chart builders (`charts.py`) untested in headless env |
| `persistence` | `54.9%` | Core save/load/restart covered; delete/clear_all paths untested |
| `ingestion` | `50.0%` | TXT extraction & chunking covered; binary PDF/DOCX extractors untested in automated suite |
| `providers` | `28.1%` | `MockLLMProvider` & secret redaction covered; `OllamaProvider` & `OpenAICompatibleProvider` HTTP branches lack mocked `requests` tests |
| `schemas` | `8.2%` | Import-time Pydantic field declarations execute before `trace` starts |
| `root` (`cli.py`, `config.py`, `ui_helpers.py`) | `0.0%` | Exercised manually via CLI/Streamlit, not in `tests/` |
| **Overall (`src/positionscope/`, non-UI)** | **`55.27%`** | All `src/positionscope/` including `ui_helpers.py`: **`54.57%`** |

---

## 4. Security Control Verification

| Security Control | Verification Method | Result |
|---|---|---|
| Path-traversal sanitization (`../../etc/passwd` → `passwd`) | Direct call to `sanitize_filename()` | **PASS** |
| Disallowed upload extension rejection (`.exe`) | Direct call to `validate_upload()` | **PASS** |
| Oversized upload rejection (`30 MB > 25 MB` limit) | Direct call to `validate_upload()` | **PASS** |
| Secret/API-key redaction in error strings (`Bearer sk-...`) | `test_sanitize_error_redacts_secrets` + direct check | **PASS** |
| Untrusted-document prompt-injection guard | `test_prompt_includes_injection_defense` | **PASS** |
| Parameterized SQL queries | Static scan of `repositories.py` (`?` placeholders on all user values; 1 f-string uses hardcoded column names `status = ?`, `completed_count = ?`, etc.) | **PASS** |
| Dependency CVE scan (`pip-audit` / `safety`) | Tool not installed in offline sandbox | **NOT MEASURED** |
| Authentication / CSRF / Rate Limiting | Not applicable (local single-user Streamlit app) | **NOT IMPLEMENTED** |
