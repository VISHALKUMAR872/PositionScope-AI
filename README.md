# PositionScope AI

**Controlled Empirical Evaluation of Prompt Layout, Context-Length Dilution, and Topical Distractor Competition Across Local Small Language Model Families**

PositionScope AI is a reproducible research framework and empirical study investigating why small quantized language models degrade in long-context retrieval-augmented generation (RAG). The codebase separates three mechanisms commonly conflated in multi-document question answering: (1) prompt layout (question and schema placement relative to context), (2) pure sequence-length expansion under token-matched neutral filler, and (3) topical distractor competition from BM25 hard negatives.

---

## Abstract

Long-context degradation in multi-document RAG conflates prompt layout, sequence-length dilution, and semantic interference from topically similar distractors. Using PositionScope AI, we evaluate three local quantized language model families—`qwen3.5:4b` (4.2B), `llama3.2:3b` (3.2B), and `gemma3:4b` (4B; all `Q4_K_M`, fixed `num_ctx = 16384`)—plus a within-family scale control (`llama3.2:1b`, `Q4_K_M`) on $n = 200$ held-out multi-hop HotpotQA cases (10,200 primary `Q -> Context` calls, 3,000 post hoc prompt-layout and forced-answer calls, 2,500 `llama3.2:1b` scale-contrast calls, 3,600 Mode B end-to-end BM25 RAG calls, and $n = 50$ pilot factorial and dose-response studies; 0.0% provider errors across all local Ollama runs).

Our central finding is that **prompt layout is the dominant driver of apparent long-context collapse on `llama3.2:3b` and `gemma3:4b`**. Under the default question-first template (`Q -> Context`, QA prompt hash `3cf0327b1574dd39`), expanding context from 10 to 40 chunks (~1.8k → 6.8k tokens) via token-matched neutral filler (0.09% `cl100k_base` parity, identical SHA-256 prompt manifests) collapses `llama3.2:3b` ($-0.141$ F1) and `gemma3:4b` ($-0.221$ F1; both $p_{\text{holm},8} = 0.0008$), driving `gemma3:4b` down to its closed-book baseline (`0.133` vs. `0.140` EM), whereas `qwen3.5:4b` is unaffected by neutral expansion ($-0.005$ F1, $p_{\text{holm},8} = 1.0$) and degrades selectively under topical hard negatives ($-0.061$ F1, $p_{\text{holm},8} = 0.0012$). A three-way outcome audit and forced-answer rescoring ($n = 100$) rule out abstention miscalibration as the cause of Gemma's `Q -> Context` collapse (75.0% of forced abstentions convert to wrong; EM remains $0.136$).

However, moving the question and JSON-schema instructions after the context (`json_q_after`, `Context -> Q`, paired $n = 100$) produces massive gains on `llama3.2:3b` ($+0.294$ to $+0.377$ F1) and `gemma3:4b` ($+0.303$ to $+0.396$ F1; all $p_{\text{holm},14} = 0.0014$) while leaving `qwen3.5:4b` statistically unchanged ($+0.052$ F1, $p_{\text{holm},14} = 0.1190$). In `Context -> Q`, `gemma3:4b` 40-chunk EM (`0.356`--`0.426`) remains well above its closed-book floor (`0.140`), topical-competition penalties emerge across all three 3B--4.2B families ($-0.092$ F1 on Llama, $-0.076$ F1 on Gemma, $p_{\text{holm},14} \le 0.0025$), and the `Q -> Context` opposite-sign dissociation largely disappears. Architectural differences persist in position curves: under `Context -> Q`, Llama flattens across 6.5k tokens (range `0.030`--`0.040`) while Gemma retains a U-curve (Edge--Mid gap `+0.130`--`+0.155`). Deterministic span matching against stored rendered contexts confirms `NeutralCopy = 0.000` across all runs and shows `Context -> Q` cuts literal hard-negative copying (`32.7% -> 18.8%` on Llama, `38.1% -> 25.2%` on Gemma). Finally, in Mode B end-to-end BM25 RAG sweeps (`k ∈ {2, 3, 5, 10, 20, 40}`, $n = 200$, `Context -> Q`), holding the exact $n = 148$ `BothGold@k=10` cohort fixed isolates a significant reader drop from $k = 10 \to 40$ on `gemma3:4b` ($-0.095$ EM, $p = 0.0137$; $-0.080$ F1, $p = 0.0060$), and cross-model $(k = 40 - k = 10)$ end-to-end F1 slopes diverge significantly between `gemma3:4b` and `qwen3.5:4b` ($-0.088$ F1, $p_{\text{holm},6} = 0.0204$), though Gemma's within-model end-to-end `k = 10 vs. k = 40` drop alone (`+0.038` F1, $p = 0.1245$) is not statistically significant.

---

## 1. Problem Statement and Motivation

Multi-document retrieval-augmented generation systems routinely observe accuracy degradation as more retrieved passages are added to the prompt, often attributed to "lost in the middle" position bias (Liu et al., 2024). However, standard long-context evaluations vary multiple factors simultaneously:

1. **Prompt layout (query and schema placement):** Putting the question and output-schema instructions before a multi-thousand-token context separates task framing from answer decoding by the entire document block.
2. **Sequence length:** Total prompt tokens increase, diluting attention over longer sequences.
3. **Topical competition:** Additional retrieved chunks are lexically and semantically similar to the query and gold evidence, creating plausible wrong answer spans.
4. **Runtime and baseline confounds:** Dynamic KV-cache window resizing (`num_ctx`), differing parametric closed-book floors, and abstention calibration differences can obscure true long-context behavior.

Diagnosing which mechanism dominates for a given model family determines whether an engineering intervention should change prompt layout, restrict retrieval depth $k$, filter hard negatives, or replace the base model.

---

## 2. Research Contributions and Study Chronology

To preserve strict separation between documented plans and exploratory follow-ups:

- **Documented primary protocol (`docs/ANALYSIS_PLAN.md`):** Documented after the initial 3-cell `n = 50` pilot and prior to the `n = 200` three-family `Q -> Context` expansion. Covers the `n = 200` Mode A token-matched neutral vs. hard-negative ablation (`identity_match_rate = 1.000`, 0.09% median `cl100k_base` parity, fixed `num_ctx = 16384`, identical SHA-256 prompt manifests), within-layout ceiling normalization, case-clustered bootstrap/permutation/omnibus/GEE inference, and the `n = 50` 2×2 filler-type factorial. *(The planned `n = 200` `40_low_relevance_matched8` natural-vs-synthetic TOST equivalence check was executed and passed all 4 tests; Section 6.5.)*
- **Post hoc mechanistic & RAG studies:** Conducted after inspecting the `Q -> Context` collapse to identify its cause and practical impact—specifically the three-way outcome audit, forced-answer rescoring, `Context -> Q` query-placement study (`json_q_after`), `llama3.2:1b` scale contrast, rendered-context distractor-copy span matching, Mode B end-to-end BM25 optimal-$k$ sweep, and v25 code/metric sensitivity audits (`scripts/audit_v25_reviewer_fixes.py`).

---

## 3. Methodology

### 3.1 Controlled Oracle Placement (Mode A)

For each multi-hop QA case `i ∈ {1, ..., n}`, gold evidence chunks `E_i` (`|E_i| = 2`) are placed into a sequence of `L ∈ {10, 40}` chunks at five target normalized position bins `p ∈ {0%, 25%, 50%, 75%, 100%}` using token-aware placement (`src/positionscope/context/positioner.py`, `tiktoken_cl100k_base`). Two length-invariant reference conditions are evaluated on the same $n$ cases under `Q -> Context`:

- `closed_book`: 0 context chunks (parametric memory floor, using the dedicated closed-book prompt template in `src/positionscope/experiments/prompts.py`).
- `gold_only`: 2 gold evidence chunks, 0 distractors (short-context oracle ceiling).

To separate pure context length from topical competition at $L = 40$:

- `10-hard`: 2 gold chunks + 8 BM25/HotpotQA hard negatives.
- `40-neutral`: the exact same 2 gold chunks + 8 base hard negatives from `10-hard`, plus 30 individually header+body token-matched synthetic archival filler chunks (`--distractor-mode neutral_filler --max-hard-distractors 8`).
- `40-hard`: the 2 gold chunks + 38 hard negatives.

Within `Q -> Context`, degradation is decomposed into **neutral expansion** ($\Delta_{\text{neut}} = \bar{Y}_{40\text{-neut}} - \bar{Y}_{10\text{-hard}}$) and **topical competition** ($\Delta_{\text{comp}} = \bar{Y}_{40\text{-hard}} - \bar{Y}_{40\text{-neut}}$). Because `10-hard`, `gold_only`, and `closed_book` were not re-run under `Context -> Q`, `Context -> Q` contrasts compare `40-hard` vs. `40-neutral` directly and compare `Context -> Q` against `Q -> Context` at matched $L = 40$ on the paired $n = 100$ subset.

### 3.2 Evaluation Metrics and Statistical Estimands

Primary answer scoring (`src/positionscope/evaluation/answer_metrics.py`) normalizes predictions and gold references by lowercasing, stripping punctuation (preserving `%`), collapsing whitespace, and mapping boolean `true`/`false` to `yes`/`no` when the gold answer is `yes`/`no`. **Exact Match (EM)** is $1.0$ on exact normalized equality with the gold answer or alias and $0.0$ otherwise; **Token F1** is the maximum bag-of-words token overlap F1 across gold references. Secondary standard SQuAD/HotpotQA article-stripping metrics (`exact_match_hotpotqa`, `token_f1_hotpotqa`, removing English articles `a`/`an`/`the`) are also implemented and verified against all 11 core runs (Section 6.6).

Ceiling-normalized headroom (`src/positionscope/evaluation/position_metrics.py`) is defined **strictly within the same prompt layout (`Q -> Context`)** as the ratio of case-level paired means:

$$
\hat{N}_{m, c} = \frac{\bar{Y}_{m, c} - \bar{Y}_{m, \text{CB}}}{\bar{Y}_{m, \text{GO}} - \bar{Y}_{m, \text{CB}}}
$$

where $\bar{Y}_{m, \text{CB}}$ and $\bar{Y}_{m, \text{GO}}$ are the `closed_book` and `gold_only` means over the identical $n$ cases. Ceiling normalization is **never** applied across different prompt layouts (e.g., `llama3.2:3b`'s `40-neutral` EM under `Context -> Q` is `0.506`, exceeding its `Q -> Context` `gold_only` ceiling of `0.475`).

All confidence intervals and hypothesis tests cluster at the unique `case_id` level (averaging position bins within-case before pairing) using:

- Case-clustered percentile bootstrap (`B = 10,000`, `seed = 42`).
- Two-sided paired sign-flip permutation tests (`R = 10,000`, `seed = 42`).
- Nonparametric 3-model omnibus permutation tests (within-case model-label shuffles, `R = 10,000`).
- Liang--Zeger case-clustered Generalized Estimating Equations (`scripts/analyze_unified_gee.py`) with exchangeable working correlation.
- Holm--Bonferroni family-wise error rate (FWER) adjustment.
- Paired Two One-Sided Tests (TOST, $\delta = 0.05$, $\alpha = 0.05$, 90% percentile bootstrap CI) for equivalence claims.

### 3.3 Prompt Templates and Behavioral Audits

Six versioned prompt templates are implemented in `src/positionscope/experiments/prompts.py`:

- `default` (`v1.1`, QA hash `3cf0327b1574dd39`): Question and JSON schema placed before document context (`Q -> Context`); abstention permitted.
- `json_q_after`: Document context placed before both the question and JSON-schema block (`Context -> Q`); abstention permitted.
- `json_q_after_schema_before`: JSON schema kept before document context while only `Question:` moves after context (executed at `40-hard`, `n = 100` on `gemma3:4b` and `llama3.2:3b` to isolate query distance from schema placement; Section 6.1).
- `json_q_sandwich`: Question placed before and repeated after document context (evaluated at `40-hard`, `n = 100` on `gemma3:4b`; Section 6.4).
- `forced_answer`: `Q -> Context` with explicit instruction prohibiting abstention.
- `forced_answer_q_after`: `Context -> Q` prohibiting abstention.

Behavioral mechanisms are audited via:

1. **Three-way outcome split (`scripts/audit_three_way_outcomes.py`):** Classifies completed calls into mutually exclusive `correct`, `wrong`, `abstain`, and `parse_error`, reporting conditional accuracy $P(\text{Correct} \mid \text{Answered})$.
2. **Distractor-copy matching (`scripts/analyze_distractor_copy.py`):** Matches normalized substantive wrong predictions (token-boundary match, excluding trivial stop/binary tokens) against full `rendered_context` blocks stored in SQLite to classify errors into `distractor_copy`, `gold_wrong_span`, `both_gold_and_distractor`, `neutral_filler_copy`, or `parametric_or_ungrounded`.
3. **Parser & metric sensitivity audit (`scripts/audit_v25_reviewer_fixes.py`):** Audits SQLite raw responses for string-typed `"abstained"` booleans, rescores all core runs with standard HotpotQA article stripping, and computes fixed-cohort (`BothGold@k=10`) Mode B reader drops and cross-model $(k = 40 - k = 10)$ slope tests.

### 3.4 End-to-End RAG Optimal-$k$ Sweep (Mode B)

In `end_to_end_rag` mode (`--evaluation-mode end_to_end_rag --retrieval-method bm25 --strategies relevance_first`), passages are retrieved from the 10,000-passage Wikipedia corpus at `k ∈ {2, 3, 5, 10, 20, 40}` and passed in relevance order under `json_q_after`. `scripts/analyze_optimal_k.py` reports end-to-end accuracy and $P(\text{Both Gold Retrieved})$ (`retrieval_recall_at_k >= 0.999`), while `scripts/audit_v25_reviewer_fixes.py` isolates reader degradation free of retrieval case-mix confounding by evaluating paired $k = 10 \to 20 \to 40$ performance on the fixed $n = 148$ cohort where both gold passages are already retrieved at $k = 10$.

---

## 4. System Overview

```text
Document / Dataset Ingestion (HotpotQA / PDF / DOCX / TXT / JSONL / CSV)
        │
        ▼
SQLite WAL Repository (storage/positionscope.db) + Disk Retrieval Index Cache
        │
        ├──► Mode A (controlled_oracle): token-aware bin placement + neutral/hard distractors
        └──► Mode B (end_to_end_rag): BM25 / TF-IDF / FAISS Dense / Hybrid RRF (k=60)
        │
        ▼
Prompt Builder (default, json_q_after, json_q_after_schema_before, json_q_sandwich, forced_answer)
        │
        ▼
LLM Provider Adapter (Ollama + /api/ps telemetry | OpenAI-compatible | Mock)
        │
        ▼
JSON Parser + EM/F1 (standard + HotpotQA-std) + Case-Clustered Stats / GEE / Audits / PDF Exporters
```

---

## 5. Experimental Setup

### 5.1 Environments and Hardware

| Environment | Hardware / OS | Python | Tokenizer | Scope |
|---|---|---|---|---|
| **Env A (Offline Sandbox)** | Linux `6.12.105+` (`x86_64`), 2 vCPUs | `3.11.2` | `regex_word_punct_fallback` | Offline unit/integration verification (`87` tests, `25` files), microbenchmarks |
| **Env B (Local Workstation)** | Windows 11 (`AMD64`), 16-thread Intel CPU, NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MB` VRAM, driver `591.74`), Ollama `0.40.21` | `3.13.5` | `tiktoken_cl100k_base` | All local LLM experiments, 10k-passage retrieval benchmark, repeat-run determinism, CI verification (`87` passed, `86.07%` branch coverage, `ruff`/`mypy`/`pip-audit` 0 errors) |

### 5.2 Models and Runtime Telemetry

All local runs used `temperature = 0.0`, `seed = 42`, `max_output_tokens = 256`, `format = "json"`, `think = False`, and fixed `num_ctx = 16384`. Repeat-run determinism on `llama3.2:3b` (`400` calls $\times 2$, `run_dd7189bdcf92` vs. `run_ef33c4572e00`) verified `EMs = [0.3300, 0.3300]`, `stdev = 0.000000`.

| Model | Size / Quant | SHA-256 Digest Prefix | `/api/ps` Loaded VRAM (`ctx = 16384`) | 40-Chunk P50 Prefill / Decode |
|---|---|---|---|---|
| `qwen3.5:4b` | 4.2B `Q4_K_M` | `d8b0f5e9760c` | `3.31 GiB` (`100%_gpu`, `vram_fraction = 1.0`) | `3,099.4` / `53.2` tok/s |
| `llama3.2:3b` | 3.2B `Q4_K_M` | `a80c4f17acd5` | `3.71 GiB` (`100%_gpu`, `vram_fraction = 1.0`) | `3,937.5` / `62.2` tok/s |
| `gemma3:4b` | 4B `Q4_K_M` | `68ceab7e468a` | `2.70 GiB` (`100%_gpu`, `vram_fraction = 1.0`) | `3,982.1` / `56.2` tok/s |
| `llama3.2:1b` | 1B `Q4_K_M` | `baf6a787fdff` | Not logged in `/api/ps` summary table | Not reported |

*Note:* Post-run Ollama `/api/ps` snapshots verified `vram_fraction = 1.0` (`100%_gpu`, `context_length_loaded = 16384`) across `14` logged runs (`11,000` calls total). Ollama `/api/ps` reports total allocated instance VRAM rather than per-layer KV-cache page telemetry.

### 5.3 Dataset and Preprocessing

`scripts/prepare_hotpotqa.py` loads the Hugging Face `hotpotqa/hotpot_qa` (`distractor`, `validation`) split with `seed = 42`, constructs a `10,000`-passage Wikipedia corpus stored in SQLite, and creates disjoint `hotpotqa_dev` ($n = 20$) and `hotpotqa_test` ($n = 200$) splits. Each test case stores 2 gold evidence passages and up to 45 candidate BM25/HotpotQA hard-negative distractors (of which 38 are sampled in `40-hard` prompts alongside the 2 gold passages). All three primary models received bit-for-bit identical rendered contexts (`2,000` baseline contexts manifest SHA-256 `94b2c25a...`; `1,000` neutral contexts manifest SHA-256 `d48553ca...`; `0` missing).

---

## 6. Experimental Results

All results below were measured on `hotpotqa_test` in **Env B** with `0.0%` provider errors. Detailed tables and run IDs are archived in `docs/BENCHMARK_RESULTS.md` and `data/empirical_results/*.json`.

### 6.1 Primary Finding: Prompt-Layout Sensitivity (`Context -> Q` vs. `Q -> Context`, Post Hoc Paired $n = 100$)

Moving the question and JSON-schema block from before the 40-chunk context (`default`, `Q -> Context`) to after it (`json_q_after`, `Context -> Q`) drives the largest performance shift in the entire study on `llama3.2:3b` and `gemma3:4b`, while leaving `qwen3.5:4b` statistically unchanged. Once `Q -> Context` floor effects are removed, topical competition (`40-hard` vs. `40-neutral`) is statistically significant across all three 3B--4.2B models:

| Paired Contrast (`n = 100`, 40 Chunks) | Paired $\Delta$ EM `[95% CI]` | Adjusted `p` | Paired $\Delta$ F1 `[95% CI]` | Adjusted `p` | `C->Q` 5-Bin EM (`0 -> 25 -> 50 -> 75 -> 100%`) |
|---|---|---:|---|---:|---|
| `qwen3.5:4b` `40-hard` (`C->Q - Q->C`) | `+0.050 [-0.010, +0.112]` | `0.1276` | `+0.052 [+0.000, +0.106]` | `0.1190` | `0.61 -> 0.59 -> 0.53 -> 0.55 -> 0.58` (Gap `0.065`) |
| `llama3.2:3b` `40-hard` (`C->Q - Q->C`) | `+0.224 [+0.152, +0.300]` | `0.0014` | `+0.294 [+0.223, +0.369]` | `0.0014` | `0.42 -> 0.43 -> 0.40 -> 0.43 -> 0.44` (Range `0.040`) |
| `llama3.2:3b` `40-neut` (`C->Q - Q->C`) | `+0.290 [+0.214, +0.368]` | `0.0014` | `+0.377 [+0.304, +0.453]` | `0.0014` | `0.52 -> 0.49 -> 0.50 -> 0.51 -> 0.51` (Range `0.030`) |
| `gemma3:4b` `40-hard` (`C->Q - Q->C`) | `+0.244 [+0.170, +0.320]` | `0.0014` | `+0.303 [+0.232, +0.375]` | `0.0014` | `0.41 -> 0.35 -> 0.28 -> 0.28 -> 0.46` (Gap `0.155`) |
| `gemma3:4b` `40-neut` (`C->Q - Q->C`) | `+0.322 [+0.244, +0.404]` | `0.0014` | `+0.396 [+0.329, +0.466]` | `0.0014` | `0.41 -> 0.38 -> 0.36 -> 0.41 -> 0.57` (Gap `0.130`) |
| `llama3.2:3b` `C->Q` Topical (`hard - neut`) | `-0.082 [-0.134, -0.032]` | `0.0076` | `-0.092 [-0.144, -0.041]` | `0.0024` | Mean EM `0.506 -> 0.424` / F1 `0.656 -> 0.564` |
| `gemma3:4b` `C->Q` Topical (`hard - neut`) | `-0.070 [-0.114, -0.026]` | `0.0076` | `-0.076 [-0.121, -0.033]` | `0.0025` | Mean EM `0.426 -> 0.356` / F1 `0.557 -> 0.480` |
| `llama3.2:1b` `40-hard` (`C->Q - Q->C`) | `+0.128 [+0.060, +0.200]` | `0.0021` | `+0.175 [+0.102, +0.251]` | `0.0010` | `0.18 -> 0.19 -> 0.22 -> 0.22 -> 0.24` (Gap `-0.010`) |
| `llama3.2:1b` `40-neut` (`C->Q - Q->C`) | `+0.176 [+0.118, +0.240]` | `0.0010` | `+0.243 [+0.180, +0.309]` | `0.0010` | `0.29 -> 0.16 -> 0.18 -> 0.23 -> 0.27` (Gap `+0.100`) |
| `llama3.2:3b - 1b` (`40-hard C->Q`) | `+0.214 [+0.138, +0.294]` | `0.0010` | `+0.246 [+0.166, +0.330]` | `0.0010` | — |
| `llama3.2:3b - 1b` (`40-neut C->Q`) | `+0.280 [+0.200, +0.360]` | `0.0010` | `+0.324 [+0.251, +0.399]` | `0.0010` | — |

*(Top 7 rows: 14-test Holm--Bonferroni family `p_holm_14`; bottom 4 rows: 10-test Holm--Bonferroni family `p_holm_10`. Note: `llama3.2:1b` `C->Q` topical `hard - neut` is `-0.016` EM / `-0.014` F1, `p_holm_10 = 1.0`.)*

**Schema-Placement Isolation Control (`json_q_after_schema_before`, `40-hard`, paired `n = 100`, `data/empirical_results/v26_schema_isolation_audit.json`):** Keeping the JSON schema before the context and moving **only `Question:`** to the end reproduces the full rescue on both `gemma3:4b` (`run_e4fa4b089730`: EM `0.338` / F1 `0.465`; `+0.226` EM / `+0.287` F1 vs. `Q -> Context`, `p_holm_8 = 0.0008`; 5-bin `0.43 -> 0.29 -> 0.27 -> 0.24 -> 0.46`, Gap `0.175`) and `llama3.2:3b` (`run_c71b6e3ef2b9`: EM `0.440` / F1 `0.582`; `+0.240` EM / `+0.313` F1 vs. `Q -> Context`, `p_holm_8 = 0.0008`; 5-bin `0.46 -> 0.43 -> 0.40 -> 0.43 -> 0.48`, Range `0.080`). Against `json_q_after`, both models pass formal paired `?0.05` TOST equivalence on F1 (`gemma3:4b` diff `-0.0156`, 90% CI `[-0.0446, +0.0129]`, `p_tost = 0.0271`; `llama3.2:3b` diff `+0.0183`, 90% CI `[-0.0105, +0.0467]`, `p_tost = 0.0345`, and EM `+0.0160`, `p_tost = 0.0321`), confirming that query-to-decoding distance?not schema placement?drives the effect.


### 6.2 Documented `n = 200` Question-First Study (`Q -> Context`, 10,200 Calls)

Under the default question-first layout (`Q -> Context`), `llama3.2:3b` and `gemma3:4b` suffer severe length-driven degradation from 10 to 40 chunks even under token-matched neutral filler, whereas `qwen3.5:4b` resists neutral expansion and degrades only under topical hard negatives. Ceiling-normalized headroom below applies strictly within `Q -> Context`:

| Model (Run IDs) | Condition (Calls) | Med. Native Tok. | Mean EM `[95% CI]` | Mean F1 `[95% CI]` | Norm. EM `[95% CI]` | Norm. F1 `[95% CI]` | Paired `0% - 100%` EM (`p`) |
|---|---|---:|---|---|---|---|---|
| `qwen3.5:4b` (`c0a849e2`) | `closed_book` (200) | `205.0` | `0.180 [0.130, 0.235]` | `0.255 [0.201, 0.310]` | `0.0%` | `0.0%` | — |
| `qwen3.5:4b` (`c0a849e2`) | `gold_only` (200) | `511.0` | `0.655 [0.585, 0.720]` | `0.798 [0.749, 0.846]` | `100.0%` | `100.0%` | — |
| `qwen3.5:4b` (`884a10f8`) | `10-hard` (1,000) | `1,894.0` | `0.637 [0.573, 0.698]` | `0.790 [0.746, 0.833]` | `+0.962 [0.894, 1.035]` | `+0.985 [0.931, 1.042]` | — |
| `qwen3.5:4b` (`1e367890`) | `40-neutral` (1,000) | `6,865.5` | `0.649 [0.587, 0.710]` | `0.785 [0.740, 0.830]` | `+0.987 [0.919, 1.069]` | `+0.976 [0.923, 1.034]` | — |
| `qwen3.5:4b` (`884a10f8`) | `40-hard` (1,000) | `6,955.5` | `0.582 [0.519, 0.645]` | `0.724 [0.675, 0.772]` | `+0.846 [0.767, 0.925]` | `+0.863 [0.799, 0.928]` | `+0.045` (`0.1667`) |
| `llama3.2:3b` (`30e0a663`) | `closed_book` (200) | `201.0` | `0.110 [0.070, 0.155]` | `0.171 [0.126, 0.219]` | `0.0%` | `0.0%` | — |
| `llama3.2:3b` (`30e0a663`) | `gold_only` (200) | `487.5` | `0.475 [0.405, 0.545]` | `0.610 [0.549, 0.672]` | `100.0%` | `100.0%` | — |
| `llama3.2:3b` (`2b5a87f5`) | `10-hard` (1,000) | `1,771.5` | `0.339 [0.283, 0.397]` | `0.449 [0.394, 0.504]` | `+0.627 [0.509, 0.742]` | `+0.632 [0.532, 0.731]` | — |
| `llama3.2:3b` (`a5c6806f`) | `40-neutral` (1,000) | `6,614.0` | `0.235 [0.187, 0.286]` | `0.308 [0.259, 0.358]` | `+0.343 [0.206, 0.463]` | `+0.310 [0.186, 0.419]` | — |
| `llama3.2:3b` (`2b5a87f5`) | `40-hard` (1,000) | `6,588.5` | `0.209 [0.164, 0.257]` | `0.291 [0.245, 0.339]` | `+0.271 [0.138, 0.392]` | `+0.272 [0.153, 0.381]` | `+0.220` (`0.0001`) |
| `gemma3:4b` (`31b6aa4d`) | `closed_book` (200) | `199.5` | `0.140 [0.095, 0.190]` | `0.232 [0.183, 0.284]` | `0.0%` | `0.0%` | — |
| `gemma3:4b` (`31b6aa4d`) | `gold_only` (200) | `514.5` | `0.530 [0.460, 0.600]` | `0.699 [0.641, 0.755]` | `100.0%` | `100.0%` | — |
| `gemma3:4b` (`f62beaaf`) | `10-hard` (1,000) | `1,901.0` | `0.302 [0.251, 0.354]` | `0.411 [0.361, 0.462]` | `+0.415 [0.276, 0.539]` | `+0.382 [0.264, 0.489]` | — |
| `gemma3:4b` (`41ad214a`) | `40-neutral` (1,000) | `6,813.0` | `0.133 [0.102, 0.166]` | `0.190 [0.155, 0.226]` | `-0.018 [-0.193, +0.113]` | `-0.091 [-0.238, +0.028]` | — |
| `gemma3:4b` (`f62beaaf`) | `40-hard` (1,000) | `7,004.0` | `0.136 [0.106, 0.169]` | `0.206 [0.172, 0.241]` | `-0.010 [-0.168, +0.111]` | `-0.057 [-0.198, +0.060]` | `+0.250` (`0.0001`) |

Nonparametric three-model omnibus permutation tests (`R = 10,000`) on `Q -> Context` yield: **Neutral Expansion** EM/F1 $p_{\text{omnibus}} = 0.0001$; **Topical Competition** EM $p_{\text{omnibus}} = 0.0064$, F1 $p_{\text{omnibus}} = 0.0009$. Pairwise interactions (`p_holm_12`) and unified Liang--Zeger GEE (`data/empirical_results/v21_unified_gee.json`, 9,000 observations, $200$ clusters, $\hat{\rho} = 0.374$ EM / $0.330$ F1, reference = `qwen3.5:4b`) confirm that under `Q -> Context`, `gemma3:4b` (`-0.216` F1 neutral interaction, $p < 10^{-6}$; `+0.0257` F1 per 10 hard negatives, $p = 0.0004$) and `llama3.2:3b` (`-0.136` F1 neutral interaction, $p < 10^{-6}$; `+0.0149` F1 per 10 hard negatives, $p = 0.0316$) diverge from `qwen3.5:4b`. Restricting to strictly position-matched pairs (`|ΔPos| ≤ 0.03`, $n = 182$ cases, mean `|ΔPos| = 1.42%`) yields `Q -> Context` neutral-expansion DiD of $-0.151$ F1 (`Llama - Qwen`) and $-0.288$ F1 (`Gemma - Qwen`, both $p = 0.0001$).

### 6.3 Three-Way Outcome Audit, Forced-Answer Rescoring, and Distractor-Copy Mechanism (Post Hoc)

Across all 9,000 core `Q -> Context` calls (`data/empirical_results/v21_three_way_audit.json`), parse error rate is `0.000`. At `40-hard`, `gemma3:4b` abstains on only `3.1%` of calls and answers wrongly on `83.3%`, with conditional accuracy $P(\text{Correct} \mid \text{Answered})$ dropping from `0.328` (`0%`) to `0.083` (`50%`) and `0.077` (`100%`). Under `40-neutral`, Gemma abstains on `18.1%` of calls (`25.5%` at `50%`), yet $P(\text{Correct} \mid \text{Answered})$ still drops from `0.343` to `0.094` (`50%`) and `0.130` (`100%`). Forbidding abstention on `gemma3:4b` `40-neutral` (`run_0cf73257d662`, $n = 100$, $500$ calls) reduces abstention to `2.0%` while EM remains `0.136`: across `84` paired baseline abstentions, `75.0%` (`63/84`) convert to wrong, `13.1%` (`11/84`) recover to correct, and `11.9%` (`10/84`) persist as abstentions.

Deterministic rendered-context span matching (`data/empirical_results/v22_distractor_copy.json`) yields `NeutralCopy = 0.000` across every model and condition:

| Model | Condition | `DistractorCopy` | `GoldWrongSpan` | `Parametric` | `NeutralCopy` |
|---|---|---:|---:|---:|---:|
| `qwen3.5:4b` | `10-hard` / `40-neut` (`Q->C`) | `3.2%` / `4.8%` | `69.5%` / `69.7%` | `10.5%` / `10.3%` | `0.0%` |
| `qwen3.5:4b` | `40-hard` (`Q->C` -> `C->Q`) | `11.3%` -> `7.9%` | `49.0%` -> `49.0%` | `8.0%` -> `13.4%` | `0.0%` |
| `llama3.2:3b` | `40-hard` (`Q->C` -> `C->Q`) | `32.7%` -> `18.8%` | `23.9%` -> `42.6%` | `5.8%` -> `11.0%` | `0.0%` |
| `gemma3:4b` | `40-hard` (`Q->C` -> `C->Q`) | `38.1%` -> `25.2%` | `21.0%` -> `29.8%` | `20.0%` -> `19.4%` | `0.0%` |

### 6.4 Mode B End-to-End BM25 RAG Sweep, Fixed-Cohort Reader Drop, and Cross-Model Slope Tests (Post Hoc, $n = 200$)

From `data/empirical_results/v22_optimal_k.json` and `data/empirical_results/v25_reviewer_audit.json`, BM25 $P(\text{Both Gold Retrieved})$ rises monotonically across `k ∈ {2, 3, 5, 10, 20, 40}` (`0.245 -> 0.355 -> 0.515 -> 0.740 -> 0.825 -> 0.885`) under `Context -> Q`:

| Model (Run ID) | End-to-End `k = 2` EM / F1 | End-to-End `k = 10` EM / F1 | End-to-End `k = 20` EM / F1 | End-to-End `k = 40` EM / F1 | Fixed Cohort `BothGold@k=10` ($n = 148$) `k=10 -> 40` $\Delta$ EM (`p`) | Fixed Cohort `BothGold@k=10` ($n = 148$) `k=10 -> 40` $\Delta$ F1 (`p`) |
|---|---|---|---|---|---|---|
| `qwen3.5:4b` (`4a3a4a0c`) | `0.345 / 0.441` | `0.505 / 0.625` | `0.520 / 0.649` | `0.535 / 0.675` | `-0.041 [-0.081, -0.007]` (`0.0702`) | `-0.026 [-0.057, +0.002]` (`0.0872`) |
| `llama3.2:3b` (`7e9dac33`) | `0.350 / 0.455` | `0.435 / 0.564` | `0.430 / 0.563` | `0.450 / 0.575` | `-0.014 [-0.081, +0.054]` (`0.8391`) | `-0.030 [-0.086, +0.028]` (`0.3007`) |
| `gemma3:4b` (`d7675291`) | `0.310 / 0.444` | `0.405 / 0.524` | `0.365 / 0.498` | `0.350 / 0.487` | **`-0.095 [-0.162, -0.027]` (`0.0137`)** | **`-0.080 [-0.139, -0.024]` (`0.0060`)** |

- **Within-model end-to-end `k = 10 vs. k = 40` on `gemma3:4b`:** Paired `k = 10` minus `k = 40` F1 is `+0.038 [-0.010, +0.085]` ($p = 0.1245$, not statistically significant on its own), while $k = 10$ reduces mean latency from `5.82s` to `3.49s` and median prompt tokens from `7,014` to `1,779`.
- **Fixed-cohort reader degradation (`BothGold@k=10`, $n = 148$ identical cases):** Removing retrieval case-mix confounding confirms a statistically significant reader drop from $k = 10 \to 40$ on `gemma3:4b` (`0.507 -> 0.412` EM, $p = 0.0137$; `0.657 -> 0.577` F1, $p = 0.0060$), whereas `qwen3.5:4b` and `llama3.2:3b` show no statistically significant fixed-cohort drop.
- **Direct cross-model end-to-end $(k = 40 - k = 10)$ slope tests ($n = 200$, 6-test Holm--Bonferroni):** `gemma3:4b - qwen3.5:4b` diverges significantly on F1 (`-0.088 [-0.147, -0.028]`, $p = 0.0034$, **`p_holm_6 = 0.0204`**; EM `-0.085 [-0.150, -0.020]`, $p = 0.0162$, `p_holm_6 = 0.0810`), while `llama3.2:3b` does not diverge significantly from either `qwen3.5:4b` (`p_holm_6 >= 0.517`) or `gemma3:4b` (`p_holm_6 >= 0.380`).

- **Mode B Hybrid RRF comparison (`data/empirical_results/v31_mode_b_hybrid_vs_bm25.json`, `3,600` calls, `Context -> Q`):** Switching from BM25 to Hybrid RRF (`k = 60`, `P(BothGold)` `0.760` at `k = 10`, `0.900` at `k = 40`) yields `qwen3.5:4b` `0.689` F1 (`run_95915020704c`), `llama3.2:3b` `0.575` F1 (`run_80d6ccccc37d`), and lifts `gemma3:4b` (`run_d0d48c57554f`) at `k = 40` by **`+0.055` F1 (`0.487 -> 0.542`, `p = 0.0245`)**, reducing Gemma's fixed-cohort `BothGold@k=10` (`n = 152`) drop to `-0.032` F1 (`p = 0.304`) and eliminating the cross-model `gemma - qwen` slope divergence (`p_holm_6 = 0.562`).
- **Mitigation tests (`data/empirical_results/v28_mitigation_sweep.json`, paired `?0.05` TOST):**
  - *Mode B `balanced_edge` vs. `relevance_first` (`k = 40`, `n = 200`, `Context -> Q`):* On `gemma3:4b` (`run_1362164d2777`), edge reordering yields `0.345 / 0.481` vs. `0.350 / 0.487`?**formally equivalent within `?0.05`** on both EM (`p_tost = 0.0469`) and F1 (`p_tost = 0.0331`), failing to rescue Gemma at `k = 40`. On `llama3.2:3b` (`run_ee130b0a861a`), `balanced_edge` trends negative (`0.405 / 0.531` vs. `0.450 / 0.575`, `-0.044` F1, 95% CI `[-0.088, -0.001]`, raw `p = 0.0507`, `p_holm_8 = 0.203`).
  - *Mode A `json_q_sandwich` (`40-hard`, `n = 100`, `gemma3:4b`, `run_9d3ca25bd9d8`):* Repeating the question before and after context (`0.278 / 0.402`) beats `default` (`+0.166` EM / `+0.224` F1, `p_holm_8 = 0.0008`), but underperforms pure `json_q_after` (`-0.078` EM raw `p = 0.0265` / `p_holm_8 = 0.1325`; `-0.079` F1 raw `p = 0.0172` / `p_holm_8 = 0.1032`). Pure `Context -> Q` + compact top-`k` (`k <= 10`) outperforms both `balanced_edge` and `json_q_sandwich`.


### 6.5 Pilot Mechanistic Studies ($n = 50$ Subset) and Paired 10k-Passage Retrieval ($n = 200$)

- **2×2 Hard-Negative × Filler-Type Factorial ($n = 50$, `2,000` calls, `Q -> Context`):** No statistically significant synthetic-vs.-natural filler main effect was detected on Llama ($p = 1.000$ EM, $p = 0.874$ F1) or Qwen ($p = 0.323$ EM, $p = 0.089$ F1; all $p_{\text{holm},12} \ge 0.708$). Under paired TOST ($\delta = 0.05$, $\alpha = 0.05$, 90% CI) on `lowr_matched8 - neut8`, strict equivalence remains `inconclusive` at $n = 50$ (Qwen F1 90% CI `[-0.056, +0.014]`, $p_{\text{TOST}} = 0.086$; Llama F1 90% CI `[-0.014, +0.073]`, $p_{\text{TOST}} = 0.201$).
- **5-Point Hard-Negative Dose-Response (`k ∈ {0, 8, 18, 28, 38}`, 40 chunks, $n = 50$, `0.055%` token spread):** `qwen3.5:4b` degrades linearly across $0 \to 38$ ($-0.072$ F1, $p_{\text{holm},5} = 0.0460$). `llama3.2:3b` drops $-0.113$ F1 on $0 \to 8$ ($p_{\text{holm},5} = 0.0060$) followed by a descriptive plateau on $8 \to 38$ (paired $8 \to 38$ F1 $-0.001$ `[-0.048, +0.047]`, $p = 0.9776$).
- **Paired 10k-Passage Retrieval ($n = 200$):** Hybrid RRF (`k = 60`, Recall@10 `0.880`, P50 `43.1 ms`), BM25 (`0.870`, P50 `25.8 ms`), and sparse TF-IDF (`0.865`, P50 `7.43 ms`) all outperform neural dense retrieval (`all-MiniLM-L6-v2` + FAISS, `0.785`, $p_{\text{holm},6} \le 0.0024$) while not differing significantly from one another ($p_{\text{holm},6} \ge 0.639$).

### 6.6 Parser & Metric Sensitivity Audits (`data/empirical_results/v25_reviewer_audit.json`)

1. **String-boolean parser audit (`28,950` completed SQLite rows):** Earlier versions of `parser.py` coerced `"abstained"` with `bool(...)`, which evaluates `"false"` as `True`. Fixed via `_parse_bool()`. Auditing all `28,950` completed rows confirms **`0` string-boolean rows** across all three primary families (`qwen3.5:4b` `9,695`, `llama3.2:3b` `10,500`, `gemma3:4b` `6,138`), and `5` string `"false"` / `8` string `"true"` rows (`0.2%`) in `llama3.2:1b` (`2,500` rows).
2. **Standard HotpotQA article-stripping rescoring (11 core runs):** Removing `a`/`an`/`the` shifts EM by `0.000` to `+0.028` and F1 by `-0.0019` to `+0.0067` (e.g., `qwen3.5:4b` `10-hard` `0.637 -> 0.651`, `40-hard` `0.582 -> 0.596`, `40-neut` `0.649 -> 0.663`; `llama3.2:3b` `C->Q` `40-neut` `0.506 -> 0.528`, `40-hard` `0.424 -> 0.436`; `gemma3:4b` `C->Q` `40-neut` `0.426 -> 0.448`, `40-hard` `0.356 -> 0.370`), leaving all directional contrasts unchanged.

---

## 7. Results Interpretation

1. **Prompt layout dominates apparent length collapse on Llama and Gemma:** Placing the question and schema instructions before 6.5k tokens causes severe degradation on `llama3.2:3b` and `gemma3:4b`, whereas `qwen3.5:4b` is robust to layout. Moving the question and schema to the end (`Context -> Q`) restores `+0.29` to `+0.40` F1 on Llama and Gemma.
2. **Universal topical competition under `Context -> Q`:** Once `Q -> Context` floor effects are removed, all three 3B--4.2B models exhibit comparable topical-competition penalties (`-0.061` to `-0.092` F1), driven in part by literal copying of hard-negative spans (`NeutralCopy = 0.0%`).
3. **Architectural separation in position curves and Mode B reader decay:** Under `Context -> Q`, `llama3.2:3b` flattens across 6.5k tokens while `gemma3:4b` retains a pronounced U-curve peaking at `100%` recency (`0.570` EM on `40-neutral`), consistent with its 5:1 local sliding-window attention. In Mode B BM25 RAG, this steeper reader decay manifests as a significant `-0.095` EM / `-0.080` F1 drop on the fixed `BothGold@k=10` cohort and a significant `-0.088` F1 $(k = 40 - k = 10)$ slope divergence relative to `qwen3.5:4b`.

---

## 8. Installation and Environment Setup

**Requirements:** Python `>= 3.11` (CI tested on `3.11` and `3.13`). Core dependencies are specified in `requirements.txt` (`streamlit`, `pydantic`, `python-dotenv`, `pypdf`, `python-docx`, `pandas`, `numpy`, `plotly`, `fpdf2`, `requests`, `pytest>=9.0.3,<10.0.0`). Optional packages for HotpotQA preparation and neural retrieval: `datasets`, `tiktoken`, `sentence-transformers`, `faiss-cpu`. Local LLM execution requires [Ollama](https://ollama.com/).

```bash
git clone https://github.com/VISHALKUMAR872/PositionScope-AI.git
cd PositionScope-AI
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install tiktoken datasets   # required for HotpotQA prep and exact cl100k token counts
cp .env.example .env
```

---

## 9. Usage and Reproduction Instructions

### 9.1 Verify Installation and CI Gates (Offline)

```bash
PYTHONPATH=src pytest -v --cov=positionscope --cov-branch --cov-fail-under=80
ruff check src tests app.py pages
mypy src/positionscope --ignore-missing-imports
pip-audit -r requirements.txt
```

### 9.2 Prepare Held-Out HotpotQA Splits

```bash
PYTHONPATH=src python scripts/prepare_hotpotqa.py --test-cases 200 --dev-cases 20 --seed 42
```

### 9.3 Reproduce Core Empirical Studies (Ollama)

Pull models (`ollama pull qwen3.5:4b`, `ollama pull llama3.2:3b`, `ollama pull gemma3:4b`, `ollama pull llama3.2:1b`), then run:

```bash
# Mode A: Primary 10 & 40-chunk hard-negative sweep (Q -> Context)
PYTHONPATH=src python scripts/run_empirical_study.py \
  --dataset hotpotqa_test --provider ollama --model gemma3:4b \
  --cases 200 --context-lengths 10 40 --strategies baseline_order \
  --distractor-mode hard_negative --num-ctx 16384 --workers 2 \
  --out-dir data/empirical_results

# Mode A: Token-matched 40-chunk neutral-filler ablation
PYTHONPATH=src python scripts/run_empirical_study.py \
  --dataset hotpotqa_test --provider ollama --model gemma3:4b \
  --cases 200 --context-lengths 40 --strategies baseline_order \
  --distractor-mode neutral_filler --max-hard-distractors 8 \
  --num-ctx 16384 --workers 2 --out-dir data/empirical_results

# Mode A: Prompt-layout robustness (Context -> Q; use json_q_after_schema_before to isolate query placement)
PYTHONPATH=src python scripts/run_empirical_study.py \
  --dataset hotpotqa_test --provider ollama --model gemma3:4b \
  --cases 100 --context-lengths 40 --strategies baseline_order \
  --distractor-mode hard_negative --prompt-template json_q_after \
  --num-ctx 16384 --workers 2 --out-dir data/empirical_results

# Mode B: End-to-end BM25 optimal-k sweep (k in {2, 3, 5, 10, 20, 40})
PYTHONPATH=src python scripts/run_empirical_study.py \
  --dataset hotpotqa_test --provider ollama --model gemma3:4b \
  --evaluation-mode end_to_end_rag --retrieval-method bm25 \
  --cases 200 --context-lengths 2 3 5 10 20 40 --strategies relevance_first \
  --prompt-template json_q_after --num-ctx 16384 --workers 2 \
  --out-dir data/empirical_results
```

### 9.4 Run Audit, GEE, Optimal-$k$, Sensitivity Audits, and Interactive UI

```bash
# Three-way outcome audit & forced-answer conversion
PYTHONPATH=src python scripts/audit_three_way_outcomes.py --dir data/empirical_results --run-ids <RUN_IDS>

# Distractor-copy span analysis (reads rendered_context from SQLite)
PYTHONPATH=src python scripts/analyze_distractor_copy.py --db storage/positionscope.db --run-ids <RUN_IDS>

# Mode B optimal-k decomposition
PYTHONPATH=src python scripts/analyze_optimal_k.py --dir data/empirical_results --run-ids <RUN_IDS>

# Parser string-boolean scan, HotpotQA-std rescore, fixed-cohort Mode B & cross-model slope tests
PYTHONPATH=src python scripts/audit_v25_reviewer_fixes.py \
  --dir data/empirical_results --db storage/positionscope.db \
  --out-json data/empirical_results/v25_reviewer_audit.json

# Launch Streamlit research dashboard
streamlit run app.py
```

---

## 10. Repository Structure

```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff, mypy, pytest-cov >= 80%, pip-audit)
├── app.py & pages/                 # Streamlit interactive workbench
├── src/positionscope/
│   ├── context/                    # Token counter, token-aware positioner, ordering strategies
│   ├── datasets/                   # Synthetic benchmark generator, JSONL/CSV importer, validator
│   ├── evaluation/                 # EM/F1 (primary + HotpotQA-std), evidence metrics, ceiling norm, bootstrap/TOST
│   ├── experiments/                # Prompt templates, JSON parser, planner, crash-safe runner
│   ├── ingestion/                  # PDF/DOCX/TXT extraction and chunking
│   ├── persistence/                # SQLite WAL database and repositories
│   ├── providers/                  # Ollama (/api/ps telemetry), OpenAI-compatible, Mock adapters
│   ├── reporting/                  # Plotly charts, CSV/JSON/PDF exporters
│   ├── retrieval/                  # BM25, TF-IDF, FAISS dense, Hybrid RRF, reranker, disk cache
│   └── schemas/                    # Pydantic v1/v2-compatible experiment and result schemas
├── scripts/                        # Study runners, GEE, audits, optimal-k, v25 sensitivity audit, release bundler
├── tests/                          # 25 test modules (87 unit and integration tests, 86.07% branch coverage)
├── docs/                           # BENCHMARK_RESULTS.md, ANALYSIS_PLAN.md, ARCHITECTURE.md
├── data/empirical_results/         # Audit/GEE/optimal-k/v25 JSONs, blind audit CSV, compressed raw_csvs/*.csv.gz
├── CITATION.cff                    # Software citation metadata
├── Makefile & Dockerfile           # Reproducibility targets and container definition
└── pyproject.toml & requirements.txt
```

---

## 11. Limitations and Known Issues

1. **`Context -> Q` sample size:** The `Context -> Q` (`json_q_after`) decomposition (`gold_only`, `10-hard`, `40-neutral`, `40-hard`) and `json_q_after_schema_before` isolation control were executed post hoc at $n = 100$ across all three primary families (`qwen3.5:4b`, `llama3.2:3b`, `gemma3:4b`), whereas the primary `Q -> Context` grid spans all $n = 200$ cases.
2. **Model scale and quantization:** Evaluated models are quantized 1B--4.2B local models (`Q4_K_M`). Extending the within-family scale contrast beyond `llama3.2:1b` vs. `3b` to ≥ 7B–70B models and `Q4` vs. `Q8` quantization remains future work.
3. **Single benchmark domain:** All real-LLM experiments use multi-hop Wikipedia QA (`hotpotqa_test`). Generalization to single-hop, domain-specific, or longer (≥ 32k) documents is not yet tested.
4. **Pilot sample size for TOST equivalence:** The 2×2 filler-type factorial and 5-point dose-response studies were executed on $n = 50$ cases under `Q -> Context`; strict $\pm 0.05$ F1 TOST equivalence remains inconclusive at $n = 50$, and the planned $n = 200$ natural low-relevance expansion was not run.
5. **Human audit pending annotation:** `data/empirical_results/human_audit_150_blind.csv` (150 stratified answers) has been exported via `scripts/human_audit.py`, but two-annotator labeling and Cohen's $\kappa$ scoring have not yet been completed.
6. **Per-call data packaging:** Compressed per-call CSVs are archived under `data/empirical_results/raw_csvs/*.csv.gz` so every table and statistical test can be re-derived directly from this repository, while uncompressed `run_*` JSON/PDF dumps and `storage/positionscope.db` remain gitignored (full SQLite/prompt archival supported via `scripts/build_release_artifact.py`).
7. **Hardware telemetry granularity:** Ollama `/api/ps` confirms 100% GPU residency of the reported loaded instance footprint at `context_length = 16384`, but per-layer KV-cache allocation was not profiled via internal CUDA counters.

---

## 12. Citation

This repository is an active research project and has not yet undergone peer review. Citation metadata is provided in `CITATION.cff`:

```bibtex
@software{positionscope_ai_2026,
  title   = {PositionScope AI: Prompt Layout, Context-Length Dilution, and Topical Distractor Competition Across Small LLM Families},
  author  = {Vishal Kumar},
  year    = {2026},
  version = {0.30.0},
  url     = {https://github.com/VISHALKUMAR872/PositionScope-AI}
}
```

## 13. License

Released under the [MIT License](LICENSE).

### Cross-Dataset Replication: MuSiQue (`n = 100`, `40-hard`, 2–4 Hop QA)

Replicating the `Q → Context` vs. `Context → Q` contrast on a 10,000-passage MuSiQue corpus (`bdsaglam/musique`, `scripts/prepare_musique.py`, `data/empirical_results/v32_musique_replication.json`, 3,000 calls, `0.0%` errors) reproduces the exact three-family split:

| Model | `Q → Context` (EM / F1) | `Context → Q` (EM / F1) | Δ EM | Δ F1 | $p_{\text{Holm-6}}$ (EM / F1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen3.5:4b` | `0.288 / 0.3760` | `0.272 / 0.3894` | `-0.016` | `+0.0134` | `1.0 / 1.0` |
| `llama3.2:3b` | `0.066 / 0.1098` | `0.190 / 0.2705` | **`+0.124`** | **`+0.1608`** | **`0.0012 / 0.0006`** |
| `gemma3:4b` | `0.050 / 0.0967` | `0.126 / 0.2349` | **`+0.076`** | **`+0.1382`** | **`0.0120 / 0.0006`** |

### Parameter-Scale Replication: `qwen2.5:7b` (`n = 100`, `40-hard`, 7B)

Evaluating `qwen2.5:7b` (`hotpotqa_test`, `40-hard`, 1,000 calls, `0.0%` errors, `data/empirical_results/v33_qwen7b_scale.json`) shows that prompt-layout sensitivity persists at 7B and that model generation/post-training dominates raw parameter count:

| Layout | Mean EM | Mean F1 | 5-Bin EM (`0/25/50/75/100%`) | Δ EM (95% CI) | $p_{\text{Holm-4}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Q → Context` | `0.400` | `0.5377` | `0.54 / 0.43 / 0.34 / 0.32 / 0.37` | — | — |
| `Context → Q` | **`0.482`** | **`0.6150`** | `0.52 / 0.48 / 0.44 / 0.43 / 0.54` | **`+0.082`** (`[+0.014, +0.150]`) | **`0.0448`** |

Tail-bin (`100%`) EM jumps **`+0.170`** (`p_holm_4 = 0.0148`) and positional range halves (`0.220 → 0.110`), yet the newer 4B `qwen3.5:4b` (`0.572` EM, layout-invariant) still outperforms the older 7B `qwen2.5:7b`.

