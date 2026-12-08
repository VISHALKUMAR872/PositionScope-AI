# PositionScope AI — Test Execution & Coverage Report

**Last Verified:** 2026-12-08  
**Test Suite:** 25 test modules (`3,294` lines), `87` automated unit and integration tests (`pytest` + `unittest` compatible)

---

## 1. Test Execution & CI Gate Summary

All four continuous-integration gates defined in `.github/workflows/ci.yml` pass with zero errors on Windows 11 / Python `3.13.5`:

| Gate | Command | Result |
|---|---|---|
| **Unit & Integration Tests + Branch Coverage** | `PYTHONPATH=src pytest -q --cov=positionscope --cov-branch --cov-fail-under=80` | **`87` passed**, `0` failed, **`86.07%` branch coverage** (`3,421` stmts, `988` branches; `47.23s`) |
| **Static Linting** | `ruff check src tests app.py pages` | **PASS** (`0` errors) |
| **Static Type Checking** | `mypy src/positionscope --ignore-missing-imports` | **PASS** (`0` errors across `49` source files) |
| **Dependency Security Audit** | `pip-audit -r requirements.txt` | **PASS** (`0` known vulnerabilities; `pytest>=9.0.3,<10.0.0`) |

---

## 2. Test Modules & Scope (`25` Files, `87` Tests)

| Test File | Tests | Verified Scope |
|---|---:|---|
| `tests/test_positioner.py` | 3 | Monotonic 0–100% token-aware placement, fixed distractor preservation, unequal chunk-length geometry |
| `tests/test_metrics.py` | 4 | EM normalization & aliases, Token F1, Recall@K, Evidence P/R, Edge-to-Middle Gap & Position Range |
| `tests/test_dataset_validation.py` | 3 | Unknown evidence IDs, duplicate `case_id`s, impossible context lengths, row-level JSONL/CSV validation |
| `tests/test_context_strategies.py` | 5 | `baseline_order`, `oracle_relevance_first` / `relevance_first`, `balanced_edge`, `random_order`, `hierarchical` |
| `tests/test_provider_parsing.py` | 5 | Strict/fenced JSON parsing, malformed `parse_error`, secret redaction, prompt-injection system guard |
| `tests/test_providers_http.py` | 4 | Mocked HTTP tests for `OllamaProvider` (`/api/ps` telemetry, retries) and `OpenAICompatibleProvider` |
| `tests/test_ingestion_formats.py` | 3 | Binary PDF, DOCX, and TXT document extraction and chunking |
| `tests/test_experiment_persistence.py` | 1 | Incremental SQLite WAL persistence across simulated restart and per-call error isolation |
| `tests/test_integration.py` | 1 | End-to-end ingestion → JSONL import → controlled/hierarchical/Mode B RAG run → CSV/JSON exports |
| `tests/test_enhancements.py` | 3 | Dense + Hybrid RRF + Reranker retrieval, multi-evidence Mode B, `fpdf2` PDF generation, bootstrap/McNemar |
| `tests/test_data_integrity_fixes.py` | 7 | Schema round-trips, deterministic ordering, prompt hashing, null-safe persistence |
| `tests/test_hardening_stress.py` | 4 | 8-thread SQLite WAL concurrency stress (`160/160` intact), path sanitization, upload size/extension limits |
| `tests/test_runner_concurrency_resume.py` | 4 | Multi-worker (`--workers`) runner concurrency, crash resume, deduplication of completed conditions |
| `tests/test_v9_research_features.py` | 6 | Persistent disk retrieval index cache, HotpotQA preparation utilities, multi-hop evidence checks |
| `tests/test_v10_scaling_stats.py` | 3 | Case-clustered bootstrap (`B = 10,000`), paired sign-flip permutation (`R = 10,000`), Holm–Bonferroni |
| `tests/test_v11_interaction_and_ablation.py` | 3 | Cross-model difference-in-differences (DiD) and neutral-vs-hard ablation helpers |
| `tests/test_v12_ablation_and_stats.py` | 2 | Token-matched neutral filler generation and paired ablation statistics |
| `tests/test_v13_rigor_upgrades.py` | 3 | SHA-256 prompt manifest verification, fixed `num_ctx` metadata logging, throughput percentiles |
| `tests/test_v14_token_matched_ablation.py` | 2 | Header+body token-matched archival filler parity and base-8 hard-negative identity matching |
| `tests/test_v17_position_standardized.py` | 2 | Strict `|ΔPos| ≤ 0.03` position-standardized DiD and case-equal weighting |
| `tests/test_v18_ceilings_and_telemetry.py` | 5 | Ratio-of-means ceiling normalization (`closed_book` / `gold_only`), joint cross-model bootstrap, `/api/ps` parsing |
| `tests/test_v19_tost_and_factorial.py` | 4 | Paired TOST equivalence (`±0.05`, 90% CI) and 2×2 hard-negative × filler-type factorial contrasts |
| `tests/test_v21_audit_templates_gee.py` | 4 | `json_q_after` / `forced_answer` templates, three-way outcome audit (`correct`/`wrong`/`abstain`), GEE checks |
| `tests/test_v22_mechanisms_and_mode_b.py` | 3 | Rendered-context distractor-copy span matching, Mode B optimal-$k$ decomposition, blind human-audit export |
| `tests/test_v25_reviewer_fixes.py` | 3 | `_parse_bool()` string `"false"` fix, HotpotQA article-stripping EM/F1, `json_q_after_schema_before` template |

---

## 3. Package Branch Coverage (`pytest --cov=positionscope --cov-branch`)

Measured on Windows 11 / Python `3.13.5` across all `87` tests (CI gate `>= 80%`):

| Package / Module (`src/positionscope/`) | Statements | Branches | Coverage |
|---|---:|---:|---:|
| `config.py` | 45 | 0 | `100%` |
| `context/` (`positioner`, `strategies`, `token_counter`) | 207 | 66 | `87%` |
| `datasets/` (`synthetic`, `importer`, `validator`) | 231 | 90 | `85%` |
| `evaluation/` (`answer_metrics`, `evidence_metrics`, `position_metrics`, `stats`) | 872 | 304 | `88%` |
| `experiments/` (`parser`, `planner`, `prompts`, `runner`) | 578 | 182 | `85%` |
| `ingestion/` (`chunker`, `extractors`) | 151 | 48 | `86%` |
| `persistence/` (`database`, `repositories`) | 176 | 20 | `87%` |
| `providers/` (`base`, `mock`, `ollama`, `openai_compatible`) | 375 | 106 | `81%` |
| `reporting/` (`exports`, `pdf_report`) | 179 | 48 | `98%` |
| `retrieval/` (`bm25`, `cache`, `dense`, `hybrid`, `reranker`) | 277 | 82 | `81%` |
| `schemas/` (`base`, `datasets`, `documents`, `experiments`, `results`) | 280 | 32 | `89%` |
| `cli.py` | 49 | 10 | `39%` |
| **Total (`src/positionscope/`)** | **`3,421`** | **`988`** | **`86.07%`** |

---

## 4. Security Control Verification

| Security Control | Verification Method | Result |
|---|---|---|
| Path-traversal sanitization (`../../etc/passwd` → `passwd`) | `tests/test_hardening_stress.py` (`sanitize_filename()`) | **PASS** |
| Disallowed upload extension & size rejection (`.exe`, `> 25 MB`) | `tests/test_hardening_stress.py` (`validate_upload()`) | **PASS** |
| Secret/API-key redaction in error strings (`Bearer sk-...`) | `tests/test_provider_parsing.py` | **PASS** |
| Untrusted-document prompt-injection system guard | `tests/test_provider_parsing.py` | **PASS** |
| Parameterized SQLite queries & WAL write safety | `tests/test_hardening_stress.py` (`160/160` concurrent writes) | **PASS** |
| Dependency CVE scan (`pip-audit -r requirements.txt`) | CI workflow & local Windows Python `3.13.5` | **PASS** (`0` CVEs) |
| Authentication / CSRF / Rate Limiting | Not applicable (single-user local research workbench) | **OUT OF SCOPE** |
