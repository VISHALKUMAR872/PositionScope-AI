# PositionScope AI — Measured Benchmarks & Empirical Results

> **Abstract:** We evaluate prompt layout (`Q -> Context` vs. `Context -> Q`), context-length dilution, position bias, and topical distractor competition across **three independent local quantized LLM families** (`qwen3.5:4b`, `llama3.2:3b`, and `gemma3:4b`; `Q4_K_M`, fixed `num_ctx = 16384`) plus a within-family scale control (`llama3.2:1b`) on `n = 200` held-out multi-hop HotpotQA cases (`0.0%` provider errors). Under the default question-first template (`Q -> Context`, `10,200` calls), expanding `10 -> 40` chunks with token-matched neutral filler collapses `llama3.2:3b` (`-0.141` F1) and `gemma3:4b` (`-0.221` F1; both `p_holm_12 = 0.0008`) while leaving `qwen3.5:4b` unchanged (`-0.005` F1, `p_holm_12 = 1.0`) and selectively sensitive to topical hard negatives (`-0.061` F1, `p_holm_12 = 0.0012`). Post hoc `Context -> Q` runs (`json_q_after`, paired `n = 100`) show that prompt layout is the dominant driver of the Llama/Gemma collapse (`+0.294` to `+0.396` F1, `p_holm_14 = 0.0014`), revealing universal topical competition across all three 3B–4.2B models (`-0.061` to `-0.092` F1). In Mode B end-to-end BM25 RAG (`n = 200`, `Context -> Q`), fixed-cohort `BothGold@k=10` analysis (`n = 148`) isolates a significant `k = 10 -> 40` reader drop on `gemma3:4b` (`-0.095` EM, `p = 0.0137`; `-0.080` F1, `p = 0.0060`) and a significant cross-model `(k=40 - k=10)` F1 slope divergence between `gemma3:4b` and `qwen3.5:4b` (`-0.088` F1, `p_holm_6 = 0.0204`).

All numbers in this document were measured directly by executing the codebase. Real LLM runs, 10k-passage retrieval evaluations, and local system microbenchmarks are strictly separated from offline `MockLLMProvider` verification runs. Raw CSV, JSON, and PDF outputs for all empirical runs are exported under `data/empirical_results/`. Documented estimands, TOST correction-family policies, and falsification rules are recorded in `docs/ANALYSIS_PLAN.md` (with subsequent prompt-layout, outcome-audit, distractor-copy, Mode B, and v25 sensitivity analyses labeled explicitly as post hoc).

## 1. Benchmark Environments & Live Hardware Telemetry

| Environment | Hardware / OS | Python | Tokenizer | Scope | 
| ----- | ----- | ----- | ----- | ----- | 
| **Env A (Offline Sandbox)** | Linux `6.12.105+` (`x86_64`), 2 vCPUs | `3.11.2` | `regex_word_punct_fallback` | Microbenchmarks, 10k-chunk index cache, SQLite WAL, 87-test suite (`25` files; `86.07%` branch coverage on Windows Python `3.13.5`, CI gate `>= 80%`) | 
| **Env B (User Workstation)** | Windows 11 (`AMD64`), 16-thread Intel CPU, **NVIDIA GeForce RTX 4050 Laptop GPU** (`6,141 MB` VRAM, driver `591.74`), Ollama `0.40.21` | `3.13.5` | `tiktoken_cl100k_base` | Full **3-family `n = 200` HotpotQA study (`10,200` calls, `0.0%` provider errors)**, `n = 50` 2×2 hard-negative × filler-type factorial (`2,000` calls), paired 10k-passage retrieval (`n = 200`), repeat-run variance, NVIDIA NIM smoke tests | 

### 1.1 Live GPU/CPU Execution Allocation (`/api/ps`) & 40-Chunk Throughput Distributions (`num_ctx = 16384`, `n = 1,000` calls/model)

| Model | Loaded Size (GiB) | Direct `/api/ps` VRAM Allocation | Prefill tok/s (`P10 / P50 / P90 / P95`) | Decode tok/s (`P10 / P50 / P90 / P95`) | Wall Latency s (`P10 / P50 / P90 / P95`) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`qwen3.5:4b`** (`run_1e3678900320`, `n = 1,000`) | `3.31 GiB` (`3,555,731,700 B`) | **`100%_gpu`** (`vram_fraction = 1.0`, `ctx = 16384`) | `3,071.7 / 3,099.4 / 3,122.4 / 3,127.4` | `52.5 / 53.2 / 54.0 / 54.1` | `5.80 / 6.34 / 6.84 / 6.98` | 
| **`llama3.2:3b`** (`run_a5c6806f7833`, `n = 1,000`) | `3.71 GiB` (`3,982,869,134 B`) | **`100%_gpu`** (`vram_fraction = 1.0`, `ctx = 16384`) | `3,776.6 / 3,937.5 / 4,081.6 / 4,146.4` | `59.8 / 62.2 / 64.6 / 65.4` | `4.60 / 5.15 / 5.76 / 5.95` | 
| **`gemma3:4b`** (`run_41ad214a48a8`, `n = 1,000`) | `2.70 GiB` (`2,895,065,906 B`) | **`100%_gpu`** (`vram_fraction = 1.0`, `ctx = 16384`) | `3,845.3 / 3,982.1 / 4,035.6 / 4,047.5` | `54.6 / 56.2 / 57.1 / 57.3` | `4.94 / 5.45 / 6.12 / 6.49` | 

*Supporting Residency, Sample-Count & KV-Cache Disclosure:* Live `/api/ps` memory snapshots (`size_bytes == size_vram_bytes`, `vram_fraction = 1.0`, `execution_mode = "100%_gpu"`, `context_length_loaded = 16384`) were captured directly post-run across **`14` runs (`11,000` calls total)**:

* **`n = 200` core runs (`9,000` calls):** `run_884a10f840ef` (`2,000`), `run_2b5a87f5c8cb` (`2,000`), `run_f62beaaf7797` (`2,000`), `run_1e3678900320` (`1,000`), `run_a5c6806f7833` (`1,000`), `run_41ad214a48a8` (`1,000`).

* **`n = 50` pilot factorial runs (`1,000` calls):** `run_6de3b14d3ed6` (`250`), `run_66fe204d0577` (`250`), `run_cf9ed2d856d8` (`250`), `run_ab0cac1e8940` (`250`).

* **`n = 50` pilot dose-response runs (`1,000` calls):** `run_ba36c99ebc94` (`250`), `run_a99fcb276eeb` (`250`), `run_f4fb94122dae` (`250`), `run_f366e15b675f` (`250`).
  *(Note: Ollama `/api/ps` reports total allocated GPU vs. system memory for the loaded model instance at `context_length = 16384`, confirming 100% GPU residency of the reported runtime footprint; per-layer KV-cache page allocation was not independently profiled via CUDA/llama.cpp internal counters.)*

## 2. Primary Scaled Study: Three-Family `n = 200` Independent HotpotQA Cases (Fixed `num_ctx = 16384`, `10,200` Calls, `0.0%` Provider Errors)

* **Dataset & Split:** Full held-out `hotpotqa_test` (`n = 200` independent multi-hop QA cases, `2` gold evidence passages + up to `38` BM25 hard-negative distractors per case).

* **Controlled Protocol:** Mode A (`controlled_oracle`), `baseline_order` (`5` position bins: `0%, 25%, 50%, 75%, 100%`), `closed_book` (`0` chunks), `gold_only` (`2` chunks), fixed `num_ctx = 16384`, `temperature = 0.0`, `seed = 42`, `max_output_tokens = 256`, `format = "json"`, `think = False`, prompt `v1.1` (hash `3cf0327b1574dd39`), `tiktoken_cl100k_base`.

* **Statistical Procedure Disclosure (`evaluation/stats.py`):** All 95% confidence intervals use a **case-clustered nonparametric percentile bootstrap** resampling the **`200` paired case-level values** (`B = 10,000`, `seed = 42`). All two-sided difference tests use a **paired sign-flip permutation test** (`R = 10,000`, `seed = 42`). Multiple-comparison families are controlled via **Holm–Bonferroni**.

### 2.1 `n = 200` Context-Length Scaling, Ceilings & Five-Bin Position Curves (`num_ctx = 16384`)

| Model (Run ID) | Condition (Calls) | Native `prompt_eval_count` (Med / Mean) | Mean EM `[95% Case CI]` | Mean F1 `[95% Case CI]` | 5-Bin EM (`0% / 25% / 50% / 75% / 100%`) | Edge–Mid Gap (EM) | End Decay (EM) | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **`qwen3.5:4b`** (`run_c0a849e2dd9f`) | `closed_book` (`200`) | `205.0` / `206.7` | `0.180` `[0.130, 0.235]` | `0.255` `[0.201, 0.310]` | — | — | — | 
| **`qwen3.5:4b`** (`run_c0a849e2dd9f`) | `gold_only` (`200`) | `511.0` / `518.5` | `0.655` `[0.585, 0.720]` | `0.798` `[0.749, 0.846]` | — | — | — | 
| **`qwen3.5:4b`** (`run_884a10f840ef`) | `10`-hard (`1,000`) | `1,894.0` / `1,902.6` | `0.637` `[0.573, 0.698]` | `0.790` `[0.746, 0.833]` | `0.683 / 0.629 / 0.629 / 0.626 / 0.621` | `+0.022` | `+0.061` | 
| **`qwen3.5:4b`** (`run_1e3678900320`) | `40`-neutral (`1,000`) | `6,865.5` / `6,883.0` | `0.649` `[0.587, 0.710]` | `0.785` `[0.740, 0.830]` | `0.685 / 0.660 / 0.650 / 0.640 / 0.610` | `-0.003` | `+0.075` | 
| **`qwen3.5:4b`** (`run_884a10f840ef`) | `40`-hard (`1,000`) | `6,955.5` / `7,019.5` | `0.582` `[0.519, 0.645]` | `0.724` `[0.675, 0.772]` | `0.640 / 0.565 / 0.565 / 0.545 / 0.595` | `+0.053` | `+0.045` | 
| **`llama3.2:3b`** (`run_30e0a6630737`) | `closed_book` (`200`) | `201.0` / `202.2` | `0.110` `[0.070, 0.155]` | `0.171` `[0.126, 0.219]` | — | — | — | 
| **`llama3.2:3b`** (`run_30e0a6630737`) | `gold_only` (`200`) | `487.5` / `489.6` | `0.475` `[0.405, 0.545]` | `0.610` `[0.549, 0.672]` | — | — | — | 
| **`llama3.2:3b`** (`run_2b5a87f5c8cb`) | `10`-hard (`1,000`) | `1,771.5` / `1,785.7` | `0.339` `[0.283, 0.397]` | `0.449` `[0.394, 0.504]` | `0.429 / 0.376 / 0.340 / 0.299 / 0.253` | `+0.000` | `+0.176` | 
| **`llama3.2:3b`** (`run_a5c6806f7833`) | `40`-neutral (`1,000`) | `6,614.0` / `6,612.2` | `0.235` `[0.187, 0.286]` | `0.308` `[0.259, 0.358]` | `0.365 / 0.260 / 0.180 / 0.185 / 0.185` | `+0.095` | `+0.180` | 
| **`llama3.2:3b`** (`run_2b5a87f5c8cb`) | `40`-hard (`1,000`) | `6,588.5` / `6,580.8` | `0.209` `[0.164, 0.257]` | `0.291` `[0.245, 0.339]` | **`0.355 / 0.235 / 0.170 / 0.150 / 0.135`** | `+0.075` | **`+0.220`** | 
| **`gemma3:4b`** (`run_31b6aa4dda74`) | `closed_book` (`200`) | `199.5` / `201.3` | `0.140` `[0.095, 0.190]` | `0.232` `[0.183, 0.284]` | — | — | — | 
| **`gemma3:4b`** (`run_31b6aa4dda74`) | `gold_only` (`200`) | `514.5` / `520.3` | `0.530` `[0.460, 0.600]` | `0.699` `[0.641, 0.755]` | — | — | — | 
| **`gemma3:4b`** (`run_f62beaaf7797`) | `10`-hard (`1,000`) | `1,901.0` / `1,909.7` | `0.302` `[0.251, 0.354]` | `0.411` `[0.361, 0.462]` | `0.392 / 0.338 / 0.305 / 0.246 / 0.232` | `+0.007` | `+0.160` | 
| **`gemma3:4b`** (`run_41ad214a48a8`) | `40`-neutral (`1,000`) | `6,813.0` / `6,825.7` | `0.133` `[0.102, 0.166]` | `0.190` `[0.155, 0.226]` | `0.310 / 0.105 / 0.070 / 0.070 / 0.110` | `+0.140` | `+0.200` | 
| **`gemma3:4b`** (`run_f62beaaf7797`) | `40`-hard (`1,000`) | `7,004.0` / `7,050.3` | `0.136` `[0.106, 0.169]` | `0.206` `[0.172, 0.241]` | **`0.325 / 0.135 / 0.080 / 0.065 / 0.075`** | `+0.120` | **`+0.250`** | 

**40-Chunk Five-Bin Case-Clustered 95% CIs (`n = 200` Cases/Bin):**

* **`qwen3.5:4b` (`40`-hard):** `0%` `0.640 [0.575, 0.705]` · `25%` `0.565 [0.495, 0.635]` · `50%` `0.565 [0.495, 0.635]` · `75%` `0.545 [0.475, 0.615]` · `100%` `0.595 [0.525, 0.665]`.

* **`llama3.2:3b` (`40`-hard):** `0%` **`0.355 [0.290, 0.425]`** · `25%` `0.235 [0.180, 0.295]` · `50%` `0.170 [0.120, 0.225]` · `75%` `0.150 [0.105, 0.200]` · `100%` **`0.135 [0.090, 0.185]`** *(0% CI is completely separated from 50%, 75%, and 100% CIs)*.

* **`gemma3:4b` (`40`-hard):** `0%` **`0.325 [0.260, 0.390]`** · `25%` `0.135 [0.090, 0.185]` · `50%` `0.080 [0.045, 0.120]` · `75%` `0.065 [0.035, 0.100]` · `100%` **`0.075 [0.040, 0.115]`** *(0% CI is completely separated from all four downstream bins 25%–100%)*.

* **Direct Paired Endpoint Position Contrasts (`0% − 100%` at `40`-hard, `n = 200`):** `qwen3.5:4b` EM `+0.045 [-0.010, +0.105]` (`p = 0.1667`), F1 `+0.059 [+0.010, +0.107]` (`p = 0.0185`); `llama3.2:3b` EM **`+0.220 [+0.160, +0.285]` (`p = 0.0001`)**, F1 **`+0.269 [+0.208, +0.334]` (`p = 0.0001`)**; `gemma3:4b` EM **`+0.250 [+0.180, +0.320]` (`p = 0.0001`)**, F1 **`+0.315 [+0.248, +0.385]` (`p = 0.0001`)**.

### 2.2 `n = 200` Token-Matched Context-Length vs. Topical-Competition Ablation (Fixed `num_ctx = 16384`)

**Token-Budget & Cryptographic Input Identity Proof:**

* `cl100k_base` context median (`40`-neutral vs. `40`-hard): `6,396.5` vs. `6,402.0` (**`0.09%`** difference).

* Native Ollama `prompt_eval_count` median: Llama `6,614.0` vs. `6,588.5` (**`+0.39%`**); Qwen `6,865.5` vs. `6,955.5` (**`-1.29%`**).

* Full rendered-prompt SHA-256 manifests (`0` missing): Baseline (`2,000` contexts) `94b2c25a49300e274e7a6478ef73bd08a65913173b20ace2cd099deb6b294ab7` (`identical = true`); Neutral (`1,000` contexts) `d48553ca01d60b30e9768727582dffe5faa81b66f2b09da862311c58d950fd31` (`identical = true`).

**Within-Model Decomposition (8-Test Holm–Bonferroni Family, `n = 200`, `B = 10,000 / R = 10,000`):**

| Model | Manipulation | Paired $\Delta$ EM `[95% CI]` | Raw `p` / `p_holm_12` | Paired $\Delta$ F1 `[95% CI]` | Raw `p` / `p_holm_12` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`llama3.2:3b`** | **Neutral expansion** ($40_{\text{neut}} - 10$) | **`-0.104`** `[-0.139, -0.069]` | `0.0001` / **`0.0008`** | **`-0.141`** `[-0.178, -0.105]` | `0.0001` / **`0.0008`** | 
| **`llama3.2:3b`** | **Topical competition** ($40_{\text{hard}} - 40_{\text{neut}}$) | `-0.026` `[-0.055, +0.003]` | `0.0873` / `0.3492` | `-0.017` `[-0.046, +0.013]` | `0.2608` / `0.7823` | 
| **`qwen3.5:4b`** | **Neutral expansion** ($40_{\text{neut}} - 10$) | `+0.012` `[-0.012, +0.037]` | `0.3944` / `0.7887` | `-0.005` `[-0.025, +0.016]` | `0.6482` / `0.7887` | 
| **`qwen3.5:4b`** | **Topical competition** ($40_{\text{hard}} - 40_{\text{neut}}$) | **`-0.067`** `[-0.103, -0.032]` | `0.0004` / **`0.0020`** | **`-0.061`** `[-0.091, -0.033]` | `0.0002` / **`0.0012`** | 

**Direct Cross-Model Interaction (`Llama − Qwen`, 4-Test Holm–Bonferroni Family, `n = 200`):**

| Cross-Model Interaction (`Llama − Qwen`) | Metric | Mean Diff | 95% Case CI | Raw `p` | `p_holm_4` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Neutral-Context Expansion** | **EM** | **`-0.116`** | `[-0.158, -0.074]` | `0.0001` | **`0.0004`** | 
| **Neutral-Context Expansion** | **F1** | **`-0.136`** | `[-0.180, -0.094]` | `0.0001` | **`0.0004`** | 
| **Topical Competition** | **EM** | `+0.041` | `[-0.001, +0.083]` | `0.0719` | `0.0730` | 
| **Topical Competition** | **F1** | `+0.045` | `[+0.005, +0.086]` | `0.0365` | `0.0730` | 

**Position-Standardized Neutral-Expansion Interaction (`Llama − Qwen`, `n = 200`):**

| Subset Control | Cases / Conds | Mean `|ΔPos|` | `qwen3.5:4b` $\Delta$ EM | `llama3.2:3b` $\Delta$ EM | DiD $D_{EM}$ `[95% CI]` (`p`) | DiD $D_{F1}$ `[95% CI]` (`p`) |
|---|---:|---:|---:|---:|---|---|
| **Interior bins (`25/50/75%`)** | `200` / `600` | `0.0322` | `+0.022` | `-0.125` | **`-0.147`** `[-0.200, -0.093]` (**`p = 0.0001`**) | **`-0.165`** `[-0.218, -0.113]` (**`p = 0.0001`**) |
| **Strict matched (`|ΔPos| ≤ 0.03`)** | `182` / `326` | **`0.0142`** | `+0.029` | `-0.106` | **`-0.136`** `[-0.202, -0.071]` (**`p = 0.0001`**) | **`-0.151`** `[-0.216, -0.087]` (**`p = 0.0001`**) |
| **Middle bin (`50%` alone)** | `200` / `200` | `0.0333` | `+0.020` | `-0.160` | **`-0.180`** `[-0.250, -0.110]` (**`p = 0.0001`**) | **`-0.208`** `[-0.278, -0.140]` (**`p = 0.0001`**) |

*Five-Bin Holm–Bonferroni Correction (10-Test Family: 5 Bins × 2 Metrics) & Case-Equal Weighting Verification:*

* **10-test Holm–Bonferroni (`p_holm_10`):** All **five F1 bins** (`0%` `p_holm_10 = 0.0075`, `25%` `0.0010`, `50%` `0.0010`, `75%` `0.0010`, `100%` `0.0081`) and all **three interior EM bins** (`25%` `0.0010`, `50%` `0.0010`, `75%` `0.0075`) survive 10-test FWER control. The two endpoint EM tests are nominally significant (`0%` raw `p = 0.0281`, `100%` raw `p = 0.0498`) but **do not survive 10-test Holm–Bonferroni (`p_holm_10 = 0.0562`)**.

* **Case-equal weighting verified (`evaluation/position_metrics.py:933–939`):** In both `interior_bins_25_50_75` (`n = 200` cases) and `strict_position_matched` (`n = 182` cases across `326` matched conditions), observations are averaged within each unique `case_id` before computing `delta_a`, `delta_b`, and `did = delta_b - delta_a`, guaranteeing strictly equal `1 / n_cases` weighting and zero pseudoreplication.

### 2.3 `n = 200` Direct Paired Cross-Model Ceiling-Normalized Inference (`Llama − Qwen`)

Using the ratio-of-means ceiling normalization $\hat{N}_{m,c} = (\bar{Y}_{m,c} - \bar{Y}_{m,\text{CB}})/(\bar{Y}_{m,\text{GO}} - \bar{Y}_{m,\text{CB}})$ with joint case-clustered paired bootstrap (`B = 10,000`, `0` degenerate draws). **Exact 6-test Holm–Bonferroni families:** `3 conditions (10_hard, 40_neutral, 40_hard) × 2 metrics (EM, F1) = 6 tests` per family (one 6-test family for raw differences `raw_diff_p_holm_6`, and one 6-test family for ceiling-normalized differences `norm_diff_p_holm_6`):

| Condition (`n = 200`) | `qwen3.5:4b` Norm. EM (F1) | `llama3.2:3b` Norm. EM (F1) | Raw F1 Diff `[95% CI]` (`p_holm_6`) | Norm. EM Diff `[95% CI]` (`p_holm_6`) | Norm. F1 Diff `[95% CI]` (`p_holm_6`) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`10_hard`** | `96.2%` (`98.5%`) | `62.7%` (`63.2%`) | `-0.341 [-0.395, -0.289]` (`0.0006`) | **`-0.335 [-0.471, -0.204]`** (`0.0012`) | **`-0.353 [-0.466, -0.244]`** (`0.0012`) | 
| **`40_neutral`** | **`98.7%` (`97.6%`)** | **`34.2%` (`31.0%`)** | `-0.478 [-0.533, -0.425]` (`0.0006`) | **`-0.645 [-0.800, -0.511]`** (`0.0012`) | **`-0.666 [-0.803, -0.548]`** (`0.0012`) | 
| **`40_hard`** | **`84.6%` (`86.3%`)** | **`27.1%` (`27.2%`)** | `-0.433 [-0.488, -0.379]` (`0.0006`) | **`-0.575 [-0.727, -0.441]`** (`0.0012`) | **`-0.591 [-0.723, -0.467]`** (`0.0012`) | 

### 2.4 Third-Family Replication: `gemma3:4b` vs. `qwen3.5:4b` (`n = 200`, `num_ctx = 16384`, Identical SHA-256 Manifests)

`gemma3:4b` (`Digest = 68ceab7e468a`) received the **bit-for-bit identical** `2,000` baseline contexts (`94b2c25a...`) and `1,000` neutral contexts (`d48553ca...`) as `qwen3.5:4b` and `llama3.2:3b` (`0` missing, `manifests_identical = true`), with `100%_gpu` residency (`2.70 GiB`, `ctx = 16384`).

* **Within-Model `gemma3:4b` Ablation (8-Test Holm–Bonferroni Family with Qwen, `B = 10,000 / R = 10,000`):**

  * **Neutral expansion (`10 → 40_neut`):** EM **`-0.169 [-0.213, -0.127]`** (`p_holm_12 = 0.0008`); F1 **`-0.221 [-0.264, -0.178]`** (`p_holm_12 = 0.0008`).

  * **Topical competition (`40_neut → 40_hard`):** EM `+0.003 [-0.024, +0.032]` (`p_holm_12 = 1.0000`); F1 `+0.016 [-0.015, +0.047]` (`p_holm_12 = 1.0000`).

* **Direct Cross-Model Interaction (`gemma3:4b − qwen3.5:4b`, 4-Test Holm–Bonferroni Family — ALL FOUR Significant in Opposite Directions):**

  * **Neutral-Context Expansion:** EM **`-0.181 [-0.234, -0.130]`** (**`p_holm_4 = 0.0004`**); F1 **`-0.216 [-0.266, -0.168]`** (**`p_holm_4 = 0.0004`**).

  * **Topical Competition:** EM **`+0.070 [+0.025, +0.117]`** (**`p_holm_4 = 0.0029`**); F1 **`+0.077 [+0.035, +0.121]`** (**`p_holm_4 = 0.0008`**).

* **Position-Standardized Neutral-Expansion Interaction (`gemma3:4b − qwen3.5:4b`, Case-Equal Weighting):**

  * Interior bins (`25/50/75%`, `n = 200`): EM **`-0.230 [-0.297, -0.167]`** (`p = 0.0001`), F1 **`-0.283 [-0.343, -0.225]`** (`p = 0.0001`).

  * Strict matched (`|ΔPos| ≤ 0.03`, `n = 182` cases): EM **`-0.236 [-0.314, -0.159]`** (`p = 0.0001`), F1 **`-0.288 [-0.360, -0.217]`** (`p = 0.0001`).

  * All `10` individual bin tests (`0/25/50/75/100% × EM/F1`) survive 10-test Holm–Bonferroni (largest raw `p = 0.0138` at `0%` EM).

* **Direct Paired Ceiling-Normalized Cross-Model Inference (`gemma3:4b − qwen3.5:4b`, 6-Test Holm–Bonferroni, `0` Degenerate Draws):**

  * `10_hard`: Qwen `96.2%` EM / `98.5%` F1 vs. Gemma `41.5%` EM / `38.2%` F1 → Norm. F1 Diff **`-0.602 [-0.738, -0.477]`** (`p_holm_6 = 0.0012`).

  * `40_neutral`: Qwen `98.7%` EM / `97.6%` F1 vs. Gemma **`-1.8%` EM / `-9.1%` F1** → Norm. F1 Diff **`-1.067 [-1.233, -0.935]`** (`p_holm_6 = 0.0012`).

  * `40_hard`: Qwen `84.6%` EM / `86.3%` F1 vs. Gemma **`-1.0%` EM / `-5.7%` F1** → Norm. F1 Diff **`-0.920 [-1.080, -0.789]`** (`p_holm_6 = 0.0012`).

### 2.5 Joint Three-Model × Manipulation Omnibus Analysis & Individual Normalized-Headroom CIs (`n = 200`)

**Nonparametric Omnibus 3-Model × Manipulation Permutation Tests (`R = 10,000` within-case model-label shuffles, `n = 200`):**

* **Neutral-Context Expansion (`10 → 40_neut`):** EM **`p_omnibus = 0.0001`**, F1 **`p_omnibus = 0.0001`**.

* **Topical Competition (`40_neut → 40_hard`):** EM **`p_omnibus = 0.0064`**, F1 **`p_omnibus = 0.0009`**.

**Joint 12-Test Pairwise Cross-Model Holm–Bonferroni Family (`3 Model Pairs × 2 Manipulations × 2 Metrics`, `B = 10,000 / R = 10,000`):**

| Model Pair (`B − A`) | Manipulation | EM Diff `[95% CI]` | EM `p` / `p_holm_12` | F1 Diff `[95% CI]` | F1 `p` / `p_holm_12` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| `llama3.2:3b − qwen3.5:4b` | Neutral Exp. | **`-0.116 [-0.158, -0.074]`** | `0.0001` / **`0.0012`** | **`-0.136 [-0.180, -0.094]`** | `0.0001` / **`0.0012`** | 
| `llama3.2:3b − qwen3.5:4b` | Topical Comp. | `+0.041 [-0.001, +0.083]` | `0.0719` / `0.2157` | `+0.045 [+0.005, +0.086]` | `0.0365` / `0.1460` | 
| `gemma3:4b − qwen3.5:4b` | Neutral Exp. | **`-0.181 [-0.234, -0.130]`** | `0.0001` / **`0.0012`** | **`-0.216 [-0.266, -0.168]`** | `0.0001` / **`0.0012`** | 
| `gemma3:4b − qwen3.5:4b` | Topical Comp. | **`+0.070 [+0.025, +0.117]`** | `0.0029` / **`0.0203`** | **`+0.077 [+0.035, +0.121]`** | `0.0004` / **`0.0032`** | 
| `gemma3:4b − llama3.2:3b` | Neutral Exp. | `-0.065 [-0.117, -0.015]` | `0.0143` / `0.0715` | **`-0.080 [-0.134, -0.027]`** | `0.0042` / **`0.0252`** | 
| `gemma3:4b − llama3.2:3b` | Topical Comp. | `+0.029 [-0.011, +0.070]` | `0.1677` / `0.2488` | `+0.032 [-0.008, +0.074]` | `0.1244` / `0.2488` | 

*This establishes a statistically ordered three-tier hierarchy on neutral-expansion F1 (`qwen3.5:4b > llama3.2:3b > gemma3:4b`, all three pairwise F1 contrasts `p_holm_12 <= 0.0252`), alongside a significant opposite-sign topical-competition interaction between `gemma3:4b` and `qwen3.5:4b` (`p_holm_12 = 0.0032` F1, `0.0203` EM).*

**Individual `n = 200` Ceiling-Normalized Headroom with 95% Case-Clustered Bootstrap CIs (`B = 10,000`):**

| Model (`n = 200`) | `10`-Hard Norm. EM `[95% CI]` | `10`-Hard Norm. F1 `[95% CI]` | `40`-Neutral Norm. EM `[95% CI]` | `40`-Neutral Norm. F1 `[95% CI]` | `40`-Hard Norm. EM `[95% CI]` | `40`-Hard Norm. F1 `[95% CI]` | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **`qwen3.5:4b`** | `+0.962 [0.894, 1.035]` | `+0.985 [0.931, 1.042]` | `+0.987 [0.919, 1.069]` | `+0.976 [0.923, 1.034]` | **`+0.846 [0.767, 0.925]`** | **`+0.863 [0.799, 0.928]`** | 
| **`llama3.2:3b`** | `+0.627 [0.509, 0.742]` | `+0.632 [0.532, 0.731]` | `+0.343 [0.206, 0.463]` | `+0.310 [0.186, 0.419]` | **`+0.271 [0.138, 0.392]`** | **`+0.272 [0.153, 0.381]`** | 
| **`gemma3:4b`** | `+0.415 [0.276, 0.539]` | `+0.382 [0.264, 0.489]` | `-0.018 [-0.193, +0.113]` | `-0.091 [-0.238, +0.028]` | **`-0.010 [-0.168, +0.111]`** | **`-0.057 [-0.198, +0.060]`** | 

*At `n = 200`, `llama3.2:3b`'s 40-chunk normalized headroom CIs are strictly positive (`[+0.138, +0.392]` EM, `[+0.153, +0.381]` F1), whereas all four 40-chunk CIs on `gemma3:4b` straddle `0.0`, confirming its 40-chunk performance is statistically indistinguishable from (and point-wise below) its 0-context closed-book baseline.*

### 2.6 Three-Way Outcome Audit (`Correct / Wrong / Abstain`), Forced-Answer Rescoring & Unified Case-Clustered GEE

Reanalyzing all `9,000` core `n = 200` `Q → Context` calls (`0.0%` parse errors across all runs) into mutually exclusive `correct / wrong / abstain / parse_error` outcomes and conditional accuracy `P(Correct | Answered)` rules out abstention as the primary cause of `gemma3:4b`'s cliff-edge collapse:

| Model & Condition (`n = 1,000` / cell) | Correct | Wrong | Abstain | `P(Correct | Answered)` (`0% → 50% → 100%`) |
| ----- | -----: | -----: | -----: | ----- |
| **`qwen3.5:4b`** (`40`-hard) | `58.2%` | `41.6%` | `0.2%` | `0.643 → 0.568 → 0.595` |
| **`qwen3.5:4b`** (`40`-neutral) | `64.9%` | `34.9%` | `0.2%` | `0.688 → 0.650 → 0.610` |
| **`llama3.2:3b`** (`40`-hard) | `20.9%` | `78.0%` | `1.1%` | `0.357 → 0.173 → 0.136` |
| **`llama3.2:3b`** (`40`-neutral) | `23.5%` | `72.9%` | `3.6%` | `0.367 → 0.190 → 0.194` |
| **`gemma3:4b`** (`40`-hard) | `13.6%` | **`83.3%`** | `3.1%` | **`0.328 → 0.083 → 0.077`** |
| **`gemma3:4b`** (`40`-neutral) | `13.3%` | `68.6%` | **`18.1%`** (`25.5%` at `50%`) | **`0.343 → 0.094 → 0.130`** |

* **Forced-Answer Rescoring (`run_0cf73257d662`, `gemma3:4b`, `40`-neutral, `n = 100`, `500` paired calls):** Forbidding abstention (`--prompt-template forced_answer`) reduced abstention from `18.1%` to `2.0%` (`yes_no` abstention `52.9% → 0.0%`), yet EM remained unchanged at **`0.136`** (`0.33 → 0.10 → 0.07 → 0.08 → 0.10`). Of **`84`** paired baseline abstentions, **`75.0%` (`63/84`)** converted to **wrong**, only **`13.1%` (`11/84`)** recovered to **correct**, and `11.9%` (`10/84`) still abstained.
* **Unified Case-Clustered GEE (`scripts/analyze_unified_gee.py`, `9,000` calls, `200` clusters, exchangeable $\hat{\rho} = 0.374$ EM / $0.330$ F1, reference = `qwen3.5:4b`):** Reference `is_long_40` is null (`+0.012` EM `p = 0.343`, `-0.005` F1 `p = 0.651`), `k_hard_per_10` is negative (`-0.0223` EM `p = 0.0002`, `-0.0205` F1 `p = 4.1e-5`), and `pos_quad_mid` is negative (`-0.0629` EM / `-0.0722` F1, `p < 1e-6`). Cross-model interactions replicate in opposite directions: `gemma3:4b:is_long_40` **`-0.181` EM / `-0.216` F1** (`p < 1e-6`), `gemma3:4b:k_hard_per_10` **`+0.0233` EM (`p = 0.0029`) / `+0.0257` F1 (`p = 0.0004`)**, `llama3.2:3b:is_long_40` **`-0.116` EM / `-0.136` F1** (`p < 1e-6`), `llama3.2:3b:k_hard_per_10` `+0.0137` EM (`p = 0.061`) / **`+0.0149` F1 (`p = 0.0316`)**, with steeper primacy slopes (`gemma3:4b:pos_norm` `-0.196` F1, `llama3.2:3b:pos_norm` `-0.176` F1, both `p < 1e-6`).

### 2.7 Query-Placement Robustness (`Q → Context` vs. `Context → Q`, Paired `n = 100`) & Unmasked Universal Topical Competition

Re-running `40`-chunk conditions at `n = 100` (`500` calls/run, `0.0%` errors, fixed `num_ctx = 16384`) with the **exact same question placed after the document context (`--prompt-template json_q_after`)** reveals that `Q → Context` collapse on Llama and Gemma is driven by **query-distance forgetting**, which masks their true topical-competition sensitivity:

| Paired Contrast (`n = 100`, 14-Test Holm–Bonferroni, `B = 10,000 / R = 10,000`) | Run IDs (`A` vs. `B`) | Paired $\Delta$ EM `[95% CI]` (`p_holm_14`) | Paired $\Delta$ F1 `[95% CI]` (`p_holm_14`) | `C → Q` 5-Bin EM (`0 → 25 → 50 → 75 → 100%`) |
| ----- | ----- | ----- | ----- | ----- |
| **`qwen3.5:4b` `40`-hard (`C→Q − Q→C`)** | `run_884a10f840ef` vs. `run_3f223ac77ab6` | `+0.050 [-0.010, +0.112]` (`0.1276`) | `+0.052 [+0.000, +0.106]` (`0.1190`) | `0.61 → 0.59 → 0.53 → 0.55 → 0.58` (Gap `0.065`) |
| **`llama3.2:3b` `40`-hard (`C→Q − Q→C`)** | `run_2b5a87f5c8cb` vs. `run_0ae03537774a` | **`+0.224 [+0.152, +0.300]` (`0.0014`)** | **`+0.294 [+0.223, +0.369]` (`0.0014`)** | **`0.42 → 0.43 → 0.40 → 0.43 → 0.44`** (Range `0.040`) |
| **`llama3.2:3b` `40`-neut (`C→Q − Q→C`)** | `run_a5c6806f7833` vs. `run_73f48ffc2abd` | **`+0.290 [+0.214, +0.368]` (`0.0014`)** | **`+0.377 [+0.304, +0.453]` (`0.0014`)** | **`0.52 → 0.49 → 0.50 → 0.51 → 0.51`** (Range `0.030`) |
| **`gemma3:4b` `40`-hard (`C→Q − Q→C`)** | `run_f62beaaf7797` vs. `run_acce08cf9ec5` | **`+0.244 [+0.170, +0.320]` (`0.0014`)** | **`+0.303 [+0.232, +0.375]` (`0.0014`)** | `0.41 → 0.35 → 0.28 → 0.28 → 0.46` (Gap `0.155`) |
| **`gemma3:4b` `40`-neut (`C→Q − Q→C`)** | `run_41ad214a48a8` vs. `run_3784f1756736` | **`+0.322 [+0.244, +0.404]` (`0.0014`)** | **`+0.396 [+0.329, +0.466]` (`0.0014`)** | `0.41 → 0.38 → 0.36 → 0.41 → 0.57` (Gap `0.130`) |
| **`llama3.2:3b` `C→Q` Topical (`hard − neut`)** | `run_73f48ffc2abd` vs. `run_0ae03537774a` | **`-0.082 [-0.134, -0.032]` (`0.0076`)** | **`-0.092 [-0.144, -0.041]` (`0.0024`)** | — |
| **`gemma3:4b` `C→Q` Topical (`hard − neut`)** | `run_3784f1756736` vs. `run_acce08cf9ec5` | **`-0.070 [-0.114, -0.026]` (`0.0076`)** | **`-0.076 [-0.121, -0.033]` (`0.0025`)** | — |

* **Key architectural separation under `Context → Q`:** Placing the question after the context eliminates `llama3.2:3b`'s position bias completely (range collapses from `0.220` to `0.030–0.040`) and unmasks a significant `-0.092` F1 topical-competition penalty (`p_holm_14 = 0.0024`). On `gemma3:4b`, `Context → Q` similarly unmasks a `-0.076` F1 topical-competition penalty (`p_holm_14 = 0.0025`) while preserving a deep architectural U-curve (`+0.130–0.155` Edge–Mid Gap, peak `0.570` EM / `0.707` F1 at `100%`), consistent with its 5:1 local sliding-window attention around the trailing query.

### 2.8 Within-Family Parameter-Scale Contrast: `llama3.2:1b` vs. `llama3.2:3b` (`n = 100`, `2,500` Calls, `0.0%` Errors)

Evaluating `llama3.2:1b` (`Digest = baf6a787fdff`, `Q4_K_M`, `num_ctx = 16384`) on `10/40`-hard (`run_6830ddc5216e`), `40`-neutral (`run_78cb896b08af`), `40`-hard `json_q_after` (`run_df7f2bb70537`), and `40`-neutral `json_q_after` (`run_f56bc4cb26b9`) cleanly separates family-level query-placement effects from parameter-scale capacity effects:

| Paired Contrast (`n = 100`, 10-Test Holm–Bonferroni, `B = 10,000 / R = 10,000`) | Paired $\Delta$ EM `[95% CI]` (`p_holm_10`) | Paired $\Delta$ F1 `[95% CI]` (`p_holm_10`) |
| ----- | ----- | ----- |
| **`llama3.2:1b` `40`-hard (`C→Q − Q→C`)** | **`+0.128 [+0.060, +0.200]` (`0.0021`)** | **`+0.175 [+0.102, +0.251]` (`0.0010`)** |
| **`llama3.2:1b` `40`-neut (`C→Q − Q→C`)** | **`+0.176 [+0.118, +0.240]` (`0.0010`)** | **`+0.243 [+0.180, +0.309]` (`0.0010`)** |
| **`llama3.2:1b` `C→Q` Topical (`hard − neut`)** | `-0.016 [-0.070, +0.040]` (`1.0000`) | `-0.014 [-0.069, +0.042]` (`1.0000`) |
| **Scale `3B − 1B` (`40`-hard `C→Q`)** | **`+0.214 [+0.138, +0.294]` (`0.0010`)** | **`+0.246 [+0.166, +0.330]` (`0.0010`)** |
| **Scale `3B − 1B` (`40`-neut `C→Q`)** | **`+0.280 [+0.200, +0.360]` (`0.0010`)** | **`+0.324 [+0.251, +0.399]` (`0.0010`)** |

* **Family vs. scale separation:** Query-placement rescue (`C → Q`) replicates strongly at `1B` (`0.082 → 0.210` EM hard, `0.050 → 0.226` EM neutral; `p_holm_10 <= 0.0021`), confirming it is a Llama-family property. Parameter scaling (`1B → 3B`) doubles `C → Q` accuracy (`+0.214` to `+0.280` EM, `p_holm_10 = 0.0010`), eliminates `1B`'s high truncated-JSON recovery rate (`45%–71%` at `1B` vs. `<1%` at `3B`), flattens the `40`-neutral `C → Q` U-curve (`Gap 0.100 → 0.015`), and unmasks the full topical-competition drop (`-0.014` F1 n.s. at `1B` vs. `-0.092` F1 at `3B`).

### 2.9 Behavioral Mechanism: Deterministic Distractor-Copy Analysis (`scripts/analyze_distractor_copy.py`)

String-matching normalized wrong non-abstained predictions against full `rendered_context` chunks in `storage/positionscope.db` yields **`NeutralCopy = 0.000`** across all runs and confirms literal span-copying hijacks under hard negatives that are directly mitigated by `Context → Q`:

| Model | Condition | `DistractorCopy` | `GoldWrongSpan` | `Parametric` | `NeutralCopy` |
| ----- | ----- | -----: | -----: | -----: | -----: |
| **`qwen3.5:4b`** | `10`-hard / `40`-neut (`Q→C`) | `3.2%` / `4.8%` | `69.5%` / `69.7%` | `10.5%` / `10.3%` | `0.0%` |
| **`qwen3.5:4b`** | `40`-hard (`Q→C` → **`C→Q`**) | `11.3%` → **`7.9%`** | `49.0%` → `49.0%` | `8.0%` → `13.4%` | `0.0%` |
| **`llama3.2:3b`** | `10`-hard (`Q→C`) | `22.2%` | `44.7%` | `12.0%` | `0.0%` |
| **`llama3.2:3b`** | `40`-hard (`Q→C` → **`C→Q`**) | `32.7%` → **`18.8%`** | `23.9%` → **`42.6%`** | `5.8%` → `11.0%` | `0.0%` |
| **`gemma3:4b`** | `10`-hard (`Q→C`) | `15.5%` | `53.8%` | `11.0%` | `0.0%` |
| **`gemma3:4b`** | `40`-hard (`Q→C` → **`C→Q`**) | `38.1%` → **`25.2%`** | `21.0%` → **`29.8%`** | `20.0%` → `19.4%` | `0.0%` |

### 2.10 End-to-End Optimal-$k$ RAG Study (Mode B, BM25, `n = 200`, `3,600` Calls, `Context → Q`)

Sweeping `k ∈ {2, 3, 5, 10, 20, 40}` (`1,200` calls/model, `0.0%` errors, `relevance_first`, `json_q_after`, fixed `num_ctx = 16384`) decomposes end-to-end RAG utility into BM25 `P(BothGold)` (`24.5% → 35.5% → 51.5% → 74.0% → 82.5% → 88.5%`) and conditional reader accuracy `P(Correct | BothGold)`:

| Model (Run ID) | `k = 2` EM / F1 (`P(C\|G)`) | `k = 5` EM / F1 (`P(C\|G)`) | `k = 10` EM / F1 (`P(C\|G)`) | `k = 20` EM / F1 (`P(C\|G)`) | `k = 40` EM / F1 (`P(C\|G)`) | Observed Mode B Pattern (see Sec. 6.3 for fixed-cohort & slope tests) |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| **`qwen3.5:4b`** (`run_4a3a4a0ce984`) | `0.345 / 0.441` (`0.653`) | `0.460 / 0.568` (`0.680`) | `0.505 / 0.625` (`0.622`) | `0.520 / 0.649` (`0.618`) | **`0.535 / 0.675`** (`0.593`) | Monotonic increase to `k = 40` |
| **`llama3.2:3b`** (`run_7e9dac338441`) | `0.350 / 0.455` (`0.612`) | `0.410 / 0.527` (`0.592`) | **`0.435 / 0.564`** (`0.527`) | `0.430 / 0.563` (`0.515`) | `0.450 / 0.575` (`0.492`) | Flat from `k = 10` to `40` (`98%` F1 at 4× fewer tokens) |
| **`gemma3:4b`** (`run_d7675291afc2`) | `0.310 / 0.444` (`0.571`) | `0.380 / 0.498` (`0.553`) | **`0.405 / 0.524`** (`0.507`) | `0.365 / 0.498` (`0.436`) | `0.350 / 0.487` (`0.390`) | Peak at `k = 10` (`p = 0.1245` vs. `k = 40`; fixed-cohort `BothGold@k=10` drop `-9.5 pp` EM, `p = 0.0137`) |

*On `gemma3:4b`, paired `k = 10 minus k = 40` F1 is `+0.038 [-0.010, +0.085]` (`p = 0.1245`), while `k = 10` reduces latency by `40%` (`3.49s` vs. `5.82s`) and prompt tokens by `4×` (`1,779` vs. `7,014` median).*

## 3. Pilot Mechanistic Studies (`n = 50` Subset, `40` Chunks, `num_ctx = 16384`) — Distinct from Primary `n = 200` Scope

### 3.0 Complete 2×2 Hard-Negative × Filler-Type Factorial & TOST Equivalence (`n = 50` Pilot)

To test whether synthetic archival filler introduces a boilerplate artifact relative to natural low-relevance Wikipedia text, we executed all four cells of the orthogonal **2×2 factorial** (`hard_negatives ∈ {0, 8} × filler_type ∈ {natural, synthetic}`; `2,000` calls, `0%` errors):

* **`qwen3.5:4b`:** `0`-hard natural `0.684 / 0.813` (`run_bcf191698cc7`), `0`-hard synthetic `0.708 / 0.836` (`run_66fe204d0577`), `8`-hard natural `0.660 / 0.788` (`run_6de3b14d3ed6`), `8`-hard synthetic `0.676 / 0.808` (`run_3b46ffb2b85c`).

* **`llama3.2:3b`:** `0`-hard natural `0.324 / 0.403` (`run_845a574f0463`), `0`-hard synthetic `0.340 / 0.439` (`run_ab0cac1e8940`), `8`-hard natural `0.280 / 0.354` (`run_cf9ed2d856d8`), `8`-hard synthetic `0.260 / 0.326` (`run_5bd61ce024dd`).

| Model | 2×2 Factorial Effect (`n = 50`) | EM Mean `[95% CI]` | EM `p` / `p_holm_12` | F1 Mean `[95% CI]` | F1 `p` / `p_holm_12` | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **`qwen3.5:4b`** | **Hard-Negative Main (`8 − 0`)** | `-0.0280 [-0.054, -0.002]` | `0.0549` / `0.4941` | `-0.0263 [-0.050, -0.005]` | `0.0286` / `0.2860` | 
| **`qwen3.5:4b`** | **Filler-Type Main (`Synth − Nat`)** | `+0.0200 [-0.012, +0.056]` | `0.3226` / `1.0000` | `+0.0219 [-0.002, +0.047]` | `0.0885` / `0.7080` | 
| **`qwen3.5:4b`** | **Interaction (`HardNeg × Filler`)** | `-0.0080 [-0.080, +0.068]` | `0.9135` / `1.0000` | `-0.0026 [-0.056, +0.054]` | `0.9281` / `1.0000` | 
| **`llama3.2:3b`** | **Hard-Negative Main (`8 − 0`)** | **`-0.0620 [-0.098, -0.028]`** | `0.0014` / **`0.0154`** | **`-0.0806 [-0.119, -0.043]`** | `0.0003` / **`0.0036`** | 
| **`llama3.2:3b`** | **Filler-Type Main (`Synth − Nat`)** | `-0.0020 [-0.048, +0.042]` | `1.0000` / `1.0000` | `+0.0041 [-0.045, +0.053]` | `0.8742` / `1.0000` | 
| **`llama3.2:3b`** | **Interaction (`HardNeg × Filler`)** | `-0.0360 [-0.120, +0.048]` | `0.4519` / `1.0000` | `-0.0650 [-0.154, +0.025]` | `0.1701` / `1.0000` | 

*12-Test Holm–Bonferroni Summary (2 Models × 3 Effects × 2 Metrics):* Only **`llama3.2:3b` Hard-Negative Main (`8 − 0`)** survives 12-test FWER control (`p_holm_12 = 0.0154` EM, `0.0036` F1). `qwen3.5:4b` Hard-Negative Main F1 is nominally significant (`p = 0.0286`) but does not survive 12-test correction (`p_holm_12 = 0.2860`). All `Filler-Type Main` and `Interaction` tests are null (`p_holm_12 >= 0.7080`).

* **Filler-type interpretation:** No statistically significant filler-type effect was detected (`Filler-Type Main`: `p = 1.0000` EM / `p = 0.8742` F1 on `llama3.2:3b`; `p = 0.3226` EM / `p = 0.0885` F1 on `qwen3.5:4b`; all `p_holm_12 >= 0.7080`), with no significant `HardNeg × Filler` interaction (`p_holm_12 = 1.0000`). However, strict `±0.05` TOST equivalence remains **unestablished (`inconclusive`)** at `n = 50`.

* **Paired TOST (`±0.05`, `α = 0.05`) on matched `8`-hard (`lowr_matched8 − neut8`, `n = 50`):** Qwen F1 `-0.0206` (90% CI `[-0.0561, +0.0142]`, `p_tost = 0.0863`, two-sided `p = 0.3570`); Llama F1 `+0.0284` (90% CI `[-0.0138, +0.0726]`, `p_tost = 0.2012`, two-sided `p = 0.2973`) — neither significantly different, `inconclusive` for strict `±0.05` TOST at `n = 50`.

### 3.1 Five-Point Hard-Negative Dose-Response Curve (`k ∈ {0, 8, 18, 28, 38}` at `40` Chunks, `n = 50`, `num_ctx = 16384`)

Holding total context length fixed at `40` chunks (`6,339.5`–`6,343.0` median `cl100k_base` context tokens — **`0.055%` spread** across all 5 doses) and replacing `38 − k` hard negatives with token-matched neutral filler (`run_66fe204d0577`, `run_3b46ffb2b85c`, `run_ba36c99ebc94`, `run_a99fcb276eeb`, `run_29090f521fd2` on Qwen; `run_ab0cac1e8940`, `run_5bd61ce024dd`, `run_f4fb94122dae`, `run_f366e15b675f`, `run_b61052715f58` on Llama; `0%` errors, all new `18/28` runs verified `100%_gpu`):

| Hard Negatives (`k`) | `qwen3.5:4b` EM `[95% CI]` | `qwen3.5:4b` F1 `[95% CI]` | `llama3.2:3b` EM `[95% CI]` | `llama3.2:3b` F1 `[95% CI]` | 
| ----- | ----- | ----- | ----- | ----- | 
| **`k = 0`** | `0.708` `[0.584, 0.824]` | `0.836` `[0.750, 0.912]` | `0.340` `[0.228, 0.460]` | `0.439` `[0.329, 0.548]` | 
| **`k = 8`** | `0.676` `[0.552, 0.792]` | `0.808` `[0.719, 0.887]` | `0.260` `[0.164, 0.360]` | `0.326` `[0.228, 0.428]` | 
| **`k = 18`** | `0.664` `[0.544, 0.776]` | `0.800` `[0.713, 0.877]` | `0.240` `[0.148, 0.336]` | `0.322` `[0.231, 0.418]` | 
| **`k = 28`** | `0.656` `[0.532, 0.772]` | `0.790` `[0.696, 0.873]` | `0.224` `[0.136, 0.320]` | `0.310` `[0.218, 0.406]` | 
| **`k = 38`** | `0.632` `[0.504, 0.752]` | `0.764` `[0.666, 0.851]` | `0.252` `[0.160, 0.352]` | `0.325` `[0.231, 0.421]` | 

**Step-by-Step Paired F1 Increments (5-Test Holm–Bonferroni Family per Model, `B = 10,000 / R = 10,000`):**

* **`qwen3.5:4b` (smooth linear accumulation):** `0→8` `-0.0276` (`p_holm_5 = 0.5375`) · `8→18` `-0.0083` (`1.0000`) · `18→28` `-0.0101` (`1.0000`) · `28→38` `-0.0263` (`0.6140`) · **Cumulative `0→38` `-0.0722 [-0.130, -0.022]` (`p = 0.0092`, `p_holm_5 = 0.0460`)**.

* **`llama3.2:3b` (sharp initial `0 → 8` drop followed by a descriptive `8 → 38` plateau):** **`0→8` `-0.1131 [-0.180, -0.049]` (`p = 0.0012`, `p_holm_5 = 0.0060`)** · `8→18` `-0.0039` (`1.0000`) · `18→28` `-0.0121` (`1.0000`) · `28→38` `+0.0153` (`1.0000`) · **Cumulative `0→38` `-0.1138 [-0.192, -0.034]` (`p = 0.0072`, `p_holm_5 = 0.0288`)**.

* **Pilot interpretation:** `99.4%` of `llama3.2:3b`'s observed `0 → 38` F1 hard-negative drop (`-0.1131 / -0.1138`) occurs in the initial `0 → 8` step (`p_holm_5 = 0.0060`), followed by a **descriptive plateau** across `8 → 38` (`0.326 → 0.322 → 0.310 → 0.325` F1) near its parametric floor (`0.218` F1). **Direct paired `8 → 38` contrast (`n = 50`):** `llama3.2:3b` EM `-0.008 [-0.060, +0.036]` (`p = 0.8789`), F1 **`-0.001 [-0.048, +0.047]` (`p = 0.9776`)** (95% CI lies within `±0.05`); `qwen3.5:4b` EM `-0.044 [-0.116, +0.024]` (`p = 0.2710`), F1 `-0.045 [-0.101, +0.006]` (`p = 0.1150`). Scaling the full 5-point curve to `n = 200` remains planned to validate these pilot curves.

## 4. Paired 10,000-Passage Retrieval Benchmark (Env B — HotpotQA, `n = 200` Queries)

| Retriever | Backend | Recall@5 `[95% CI]` | Recall@10 `[95% CI]` | Latency Mean / P50 / P95 (ms) | 
| ----- | ----- | ----- | ----- | ----- | 
| **Hybrid RRF (`k=60`)** | `bm25 + all-MiniLM-L6-v2` (FAISS) | `0.7525` `[0.7175, 0.7875]` | **`0.8800`** `[0.8500, 0.9100]` | `46.99` / `43.10` / `68.42` | 
| **BM25** | Pure-Python Okapi BM25 | `0.7500` `[0.7125, 0.7850]` | `0.8700` `[0.8400, 0.9000]` | `26.56` / `25.82` / `38.29` | 
| **TF-IDF Cosine** | `tfidf_cosine_sparse` | `0.7375` `[0.7025, 0.7750]` | `0.8650` `[0.8325, 0.8950]` | `8.32` / **`7.43`** / **`10.71`** | 
| **Neural Dense** | `all-MiniLM-L6-v2` + FAISS | `0.7075` `[0.6650, 0.7475]` | `0.7850` `[0.7475, 0.8225]` | `7.52` / `6.56` / `11.60` | 

* **6-Pair Holm–Bonferroni Summary:** `hybrid` (`+0.0950`, `p_holm = 0.0006`), `bm25` (`+0.0850`, `p_holm = 0.0006`), and `tfidf_cosine` (`+0.0800`, `p_holm = 0.0024`) all beat `dense` on Recall@10, while none differ significantly from each other (`hybrid − bm25` `p_holm = 0.7665`; `hybrid − tfidf_cosine` `p_holm = 0.6392`).

## 5. Exact Reproducibility Audit & System Microbenchmarks

| Parameter / Operation | Value / Measured Result | 
| ----- | ----- | 
| **`qwen3.5:4b` Digest / Quant / Size** | `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04` · `4.2B Q4_K_M gguf` | 
| **`llama3.2:3b` Digest / Quant / Size** | `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72` · `3.2B Q4_K_M gguf` | 
| **Documented `docs/ANALYSIS_PLAN.md` SHA-256** | `245c8ba5bd184e62d8cd497d22b0d7bb78ad3a072adde1a44069c3e9d81de1fc` | 
| **Primary `n = 200` Run IDs (Qwen / Llama)** | Ceilings: `run_c0a849e2dd9f` / `run_30e0a6630737` · `10/40` Hard: `run_884a10f840ef` / `run_2b5a87f5c8cb` · `40` Neutral: `run_1e3678900320` / `run_a5c6806f7833` | 
| **Direct `/api/ps` Allocation Logs (`11,000` calls)** | Qwen (`6` runs, `4,000` calls: `run_884a10f840ef`, `run_1e3678900320`, `run_6de3b14d3ed6`, `run_66fe204d0577`, `run_ba36c99ebc94`, `run_a99fcb276eeb`): `size_bytes = size_vram_bytes = 3,555,731,700`, `vram_fraction = 1.0`, `ctx = 16384`; Llama (`6` runs, `4,000` calls: `run_2b5a87f5c8cb`, `run_a5c6806f7833`, `run_cf9ed2d856d8`, `run_ab0cac1e8940`, `run_f4fb94122dae`, `run_f366e15b675f`): `size_bytes = size_vram_bytes = 3,982,869,134`, `vram_fraction = 1.0`, `ctx = 16384`; Gemma (`2` runs, `3,000` calls: `run_f62beaaf7797`, `run_41ad214a48a8`, digest `68ceab7e468a`): `size_bytes = size_vram_bytes = 2,895,065,906`, `vram_fraction = 1.0`, `ctx = 16384` | 
| **Repeat-Run Determinism (`400` calls × 2)** | `llama3.2:3b` (`run_dd7189bdcf92` vs. `run_ef33c4572e00`): `EMs = [0.3300, 0.3300]`, **`stdev = 0.000000`** | 
| **Token-aware placement (`500` × 20 chunks)** | Avg `0.4605 ms` · P50 `0.4549 ms` · P95 `0.4734 ms` | 
| **SQLite WAL read (`70` rows, `50` reads)** | `14.77 ms` → **`5.12 ms` P50** (`~2.9×` faster); 8-thread WAL write stress `160/160` intact, `0` lock errors | 
| **Persistent BM25 index cache (`10k` chunks)** | `257.40 ms` cold → **`151.18 ms` warm** (`1.7×` faster) | 
| **Offline mock pipeline (`70` conditions)** | `304.30 ms` (`230.0` conditions/sec), Peak Heap `1.70 MB` |

## 6. v25 Code, Metric, and Mode B Sensitivity Audits (Post Hoc, `data/empirical_results/v25_reviewer_audit.json`)

Executed via `scripts/audit_v25_reviewer_fixes.py` against `storage/positionscope.db` (`28,950` completed rows) and all 11 core empirical runs:

### 6.1 String-Boolean Parser Audit (`parser.py`)

Earlier versions of `parser.py` coerced `"abstained"` via `bool(...)`, which evaluated string `"false"` as `True` (fixed via `_parse_bool()`). Full database scan across `28,950` completed rows:

| Model | Total Completed Rows | String `"false"` | String `"true"` | Affected Rate |
|---|---:|---:|---:|---:|
| `qwen3.5:4b` | `9,695` | `0` | `0` | `0.00%` |
| `llama3.2:3b` | `10,500` | `0` | `0` | `0.00%` |
| `gemma3:4b` | `6,138` | `0` | `0` | `0.00%` |
| `llama3.2:1b` | `2,500` | `5` | `8` | `0.20%` (`str_false`) |

All primary three-family results (`qwen3.5:4b`, `llama3.2:3b`, `gemma3:4b`) had **zero** string-boolean misclassification.

### 6.2 Standard HotpotQA / SQuAD Article-Stripping Rescoring (`a`/`an`/`the` Removed)

| Run ID | Model & Condition | Original EM -> HotpotQA-std EM (`Δ`) | Original F1 -> HotpotQA-std F1 (`Δ`) |
|---|---|---|---|
| `run_884a10f840ef` | `qwen3.5:4b` `10-hard` (`Q->C`) | `0.637 -> 0.651` (`+0.014`) | `0.7901 -> 0.7938` (`+0.0037`) |
| `run_884a10f840ef` | `qwen3.5:4b` `40-hard` (`Q->C`) | `0.582 -> 0.596` (`+0.014`) | `0.7240 -> 0.7270` (`+0.0029`) |
| `run_1e3678900320` | `qwen3.5:4b` `40-neut` (`Q->C`) | `0.649 -> 0.663` (`+0.014`) | `0.7855 -> 0.7889` (`+0.0034`) |
| `run_2b5a87f5c8cb` | `llama3.2:3b` `10-hard` (`Q->C`) | `0.339 -> 0.344` (`+0.005`) | `0.4487 -> 0.4492` (`+0.0005`) |
| `run_2b5a87f5c8cb` | `llama3.2:3b` `40-hard` (`Q->C`) | `0.209 -> 0.210` (`+0.001`) | `0.2909 -> 0.2907` (`-0.0002`) |
| `run_a5c6806f7833` | `llama3.2:3b` `40-neut` (`Q->C`) | `0.235 -> 0.235` (`0.000`) | `0.3076 -> 0.3077` (`+0.0001`) |
| `run_f62beaaf7797` | `gemma3:4b` `10-hard` (`Q->C`) | `0.302 -> 0.303` (`+0.001`) | `0.4107 -> 0.4097` (`-0.0010`) |
| `run_f62beaaf7797` | `gemma3:4b` `40-hard` (`Q->C`) | `0.136 -> 0.137` (`+0.001`) | `0.2055 -> 0.2036` (`-0.0019`) |
| `run_41ad214a48a8` | `gemma3:4b` `40-neut` (`Q->C`) | `0.133 -> 0.134` (`+0.001`) | `0.1898 -> 0.1880` (`-0.0019`) |
| `run_3f223ac77ab6` | `qwen3.5:4b` `40-hard` (`C->Q`) | `0.572 -> 0.600` (`+0.028`) | `0.7255 -> 0.7303` (`+0.0048`) |
| `run_0ae03537774a` | `llama3.2:3b` `40-hard` (`C->Q`) | `0.424 -> 0.436` (`+0.012`) | `0.5636 -> 0.5680` (`+0.0044`) |
| `run_73f48ffc2abd` | `llama3.2:3b` `40-neut` (`C->Q`) | `0.506 -> 0.528` (`+0.022`) | `0.6556 -> 0.6622` (`+0.0067`) |
| `run_acce08cf9ec5` | `gemma3:4b` `40-hard` (`C->Q`) | `0.356 -> 0.370` (`+0.014`) | `0.4804 -> 0.4804` (`0.0000`) |
| `run_3784f1756736` | `gemma3:4b` `40-neut` (`C->Q`) | `0.426 -> 0.448` (`+0.022`) | `0.5565 -> 0.5594` (`+0.0029`) |

### 6.3 Mode B Fixed-Cohort (`BothGold@k=10`, `n = 148`) & Cross-Model `(k = 40 - k = 10)` Slope Tests

Holding the exact `n = 148` cases where BM25 already retrieved both gold passages at `k = 10` fixed removes retrieval case-mix confounding:

| Model | Fixed Cohort EM (`k=10 -> 20 -> 40`) | Paired `k=40 - k=10` EM `[95% CI]` (`p`) | Fixed Cohort F1 (`k=10 -> 40`) | Paired `k=40 - k=10` F1 `[95% CI]` (`p`) |
|---|---|---|---|---|
| `qwen3.5:4b` | `0.6216 -> 0.6014 -> 0.5811` | `-0.0405 [-0.0811, -0.0068]` (`0.0702`) | `0.7558 -> 0.7298` | `-0.0260 [-0.0565, +0.0021]` (`0.0872`) |
| `llama3.2:3b` | `0.5270 -> 0.5068 -> 0.5135` | `-0.0135 [-0.0811, +0.0541]` (`0.8391`) | `0.6629 -> 0.6334` | `-0.0295 [-0.0855, +0.0275]` (`0.3007`) |
| `gemma3:4b` | `0.5068 -> 0.4324 -> 0.4122` | **`-0.0946 [-0.1622, -0.0270]` (`0.0137`)** | `0.6573 -> 0.5768` | **`-0.0804 [-0.1385, -0.0236]` (`0.0060`)** |

**Direct Cross-Model End-to-End `(k = 40 - k = 10)` Slope Interaction Tests (`n = 200`, 6-Test Holm–Bonferroni):**

| Pair | EM Slope Diff `[95% CI]` (`p` / `p_holm_6`) | F1 Slope Diff `[95% CI]` (`p` / `p_holm_6`) |
|---|---|---|
| `gemma3:4b - qwen3.5:4b` | `-0.0850 [-0.1500, -0.0200]` (`0.0162` / `0.0810`) | **`-0.0877 [-0.1469, -0.0284]` (`0.0034` / `0.0204`)** |
| `llama3.2:3b - qwen3.5:4b` | `-0.0150 [-0.0900, +0.0550]` (`0.7864` / `0.7864`) | `-0.0391 [-0.1023, +0.0243]` (`0.2177` / `0.5171`) |
| `gemma3:4b - llama3.2:3b` | `-0.0700 [-0.1450, +0.0050]` (`0.0950` / `0.3800`) | `-0.0486 [-0.1185, +0.0199]` (`0.1724` / `0.5171`) |

### 6.4 Schema-Placement Isolation Control (`json_q_after_schema_before`, `40-hard`, Paired `n = 100`, `data/empirical_results/v26_schema_isolation_audit.json`)

Keeping the JSON schema instructions before the context and moving **only `Question:`** after the 40-chunk context (`0.0%` errors, `500` calls/model, fixed `num_ctx = 16384`):

| Model (Run ID) | `json_q_after_schema_before` EM / F1 | vs. `Q -> Context` $\Delta$ EM / F1 (`p_holm_12`) | vs. `json_q_after` $\Delta$ EM / F1 (`p_two_sided`) | Paired `?0.05` TOST vs. `json_q_after` |
|---|---|---|---|---|
| `gemma3:4b` (`run_e4fa4b089730`) | `0.338 / 0.465` (`0.43->0.29->0.27->0.24->0.46`) | `+0.226 / +0.287` (`0.0008` / `0.0008`) | `-0.018 / -0.016` (`0.412` / `0.382`) | F1 **Equivalent** (`p_tost = 0.0271`); EM borderline (`0.0548`) |
| `llama3.2:3b` (`run_c71b6e3ef2b9`) | `0.440 / 0.582` (`0.46->0.43->0.40->0.43->0.48`) | `+0.240 / +0.313` (`0.0008` / `0.0008`) | `+0.016 / +0.018` (`0.442` / `0.306`) | EM & F1 **Equivalent** (`p_tost = 0.0321` / `0.0345`) |

### 6.5 Within-Layout `Context -> Q` Decomposition & Ceiling Normalization (`n = 100`, `data/empirical_results/v29_three_family_c_to_q.json`)

Running `gold_only` (`100` calls) and `10-hard` (`500` calls) directly under `json_q_after` (`run_46f629a6e541` on `llama3.2:3b`, `run_ba394742b4fa` on `gemma3:4b`, `0.0%` errors, fixed `num_ctx = 16384`):

| Model | `gold_only` (`C->Q`) EM / F1 | `10-hard` (`C->Q`) EM / F1 (Norm. F1) | `40-neut` (`C->Q`) EM / F1 (Norm. F1) | `40-hard` (`C->Q`) EM / F1 (Norm. F1) | `10 -> 40_neut` F1 (`p` / `p_holm_12`) | `40_neut -> 40_hard` F1 (`p` / `p_holm_12`) |
|---|---|---|---|---|---|---|
| `qwen3.5:4b` | `0.670 / 0.797` | `0.610 / 0.765` (`94.2%`) | `0.604 / 0.746` (`90.9%`) | `0.572 / 0.726` (`87.2%`) | `-0.018` (`0.095` / `0.569`) | `-0.021` (`0.321` / `1.000`) |
| `llama3.2:3b` | `0.560 / 0.719` | `0.494 / 0.664` (`89.9%`) | `0.506 / 0.656` (`88.4%`) | `0.424 / 0.564` (`71.7%`) | `-0.008` (`0.704` / `1.000`) | **`-0.092`** (`0.0004` / **`0.0032`**) |
| `gemma3:4b` | `0.640 / 0.791` | `0.488 / 0.622` (`70.8%`) | `0.426 / 0.557` (`59.6%`) | `0.356 / 0.480` (`46.4%`) | `-0.065` (`0.0156` / `0.0624`) | **`-0.076`** (`0.0005` / **`0.0035`**) |

### 6.6 Mitigation Sweep: `balanced_edge` (Mode B, `k = 40`, `n = 200`) & `json_q_sandwich` (Mode A, `40-hard`, `n = 100`, `data/empirical_results/v28_mitigation_sweep.json`)

| Comparison (Run ID) | Base EM / F1 | Mitigation EM / F1 | Paired $\Delta$ EM (`p` / `p_holm_12`) | Paired $\Delta$ F1 (`p` / `p_holm_12`) | Paired `?0.05` TOST Conclusion |
|---|---|---|---|---|---|
| Mode B `balanced_edge` vs. `relevance_first`, `gemma3:4b` (`run_1362164d2777`, `n = 200`) | `0.350 / 0.487` | `0.345 / 0.481` | `-0.005` (`1.000` / `1.000`) | `-0.006` (`0.817` / `1.000`) | **Equivalent** on EM (`p_tost = 0.0469`) & F1 (`0.0331`) |
| Mode B `balanced_edge` vs. `relevance_first`, `llama3.2:3b` (`run_ee130b0a861a`, `n = 200`) | `0.450 / 0.575` | `0.405 / 0.531` | `-0.045` (`0.108` / `0.325`) | `-0.044` (`0.051` / `0.203`) | Inconclusive (trends negative) |
| Mode A `json_q_sandwich` vs. `default`, `gemma3:4b` (`run_9d3ca25bd9d8`, `n = 100`) | `0.112 / 0.178` | `0.278 / 0.402` | **`+0.166`** (`0.0001` / **`0.0008`**) | **`+0.224`** (`0.0001` / **`0.0008`**) | Significantly better than `Q -> Context` |
| Mode A `json_q_sandwich` vs. `json_q_after`, `gemma3:4b` (`run_9d3ca25bd9d8`, `n = 100`) | `0.356 / 0.480` | `0.278 / 0.402` | `-0.078` (`0.0265` / `0.1325`) | `-0.079` (`0.0172` / `0.1032`) | Nominally worse than pure `Context -> Q` |

### 6.7 Scaled `n = 200` Synthetic-vs.-Natural Filler TOST Equivalence (`data/empirical_results/v30_n200_filler_tost.json`)

Scaling `40_low_relevance_matched8` (natural low-overlap Wikipedia padding + base-8 hard negatives) to all `n = 200` cases (`1,000` calls/model, `0.0%` errors, `Q -> Context`, fixed `num_ctx = 16384`) resolves the `n = 50` inconclusive pilot and establishes formal `?0.05` TOST equivalence across all 4 tests (per-model and 4-test Holm?Bonferroni family):

| Model (Run ID) | Metric | `40_neutral` | `40_low_rel_matched8` | Diff (`90% CI`) | `p_tost_boot` / `p_tost_perm` | `p_tost_holm_4` | Verdict |
|---|---|---:|---:|---|---|---|---|
| `qwen3.5:4b` (`run_16ac788c0677`) | EM | `0.649` | `0.621` | `-0.028` (`[-0.049, -0.009]`) | `0.0447` / `0.0407` | **`0.0447`** | **Equivalent** |
| `qwen3.5:4b` (`run_16ac788c0677`) | F1 | `0.786` | `0.769` | `-0.016` (`[-0.032, -0.000]`) | `0.0005` / `0.0001` | **`0.0020`** | **Equivalent** |
| `llama3.2:3b` (`run_01e0def7097e`) | EM | `0.235` | `0.223` | `-0.012` (`[-0.038, +0.014]`) | `0.0074` / `0.0082` | **`0.0148`** | **Equivalent** |
| `llama3.2:3b` (`run_01e0def7097e`) | F1 | `0.308` | `0.301` | `-0.007` (`[-0.033, +0.019]`) | `0.0033` / `0.0033` | **`0.0099`** | **Equivalent** |

### 6.8 Mode B Hybrid RRF vs. BM25 End-to-End Sweep (`k in {2, 3, 5, 10, 20, 40}`, `n = 200`, `3,600` Calls, `data/empirical_results/v31_mode_b_hybrid_vs_bm25.json`)

Hybrid RRF (`k = 60`) `P(BothGold)` rises `0.250 -> 0.350 -> 0.515 -> 0.760 -> 0.855 -> 0.900` (`0.0%` errors, `Context -> Q`, fixed `num_ctx = 16384`):

| Model (Hybrid Run ID) | Hybrid `k = 10` EM / F1 | Hybrid `k = 20` EM / F1 | Hybrid `k = 40` EM / F1 | Hybrid ? BM25 at `k = 40` F1 (`p`) | Fixed Cohort `BothGold@k=10` (`n = 152`) `k = 10 -> 40` F1 (`p`) |
|---|---|---|---|---|---|
| `qwen3.5:4b` (`run_95915020704c`) | `0.520 / 0.639` | `0.550 / 0.674` | `0.550 / 0.689` | `+0.014` (`0.335`) | `-0.025` (`0.213`) |
| `llama3.2:3b` (`run_80d6ccccc37d`) | `0.440 / 0.565` | `0.455 / 0.580` | `0.445 / 0.575` | `-0.000` (`0.992`) | `-0.042` (`0.139`) |
| `gemma3:4b` (`run_d0d48c57554f`) | `0.430 / 0.544` | `0.380 / 0.537` | `0.400 / 0.542` | **`+0.055` (`0.0245`)** | `-0.032` (`0.304`) |

## 7. Cross-Dataset Replication: MuSiQue (`v32`)

To test whether the three-family prompt-layout interaction generalizes beyond HotpotQA, we constructed a 10,000-passage MuSiQue corpus (`bdsaglam/musique`, answerable validation split, `scripts/prepare_musique.py`) with `musique_dev` (`n = 20`) and `musique_test` (`n = 100`, 2–4 hop compositional QA) and evaluated all three families at `40-hard` (`num_ctx = 16384`, 3,000 calls, `0.0%` error rate; `data/empirical_results/v32_musique_replication.json`).

- **10k-Passage Retrieval Benchmark (`data/musique_retrieval_benchmark.json`):** BM25 Recall@5 / Recall@10 = `0.4558 / 0.5192` (`35.96 ms`), TF-IDF = `0.4642 / 0.5400` (`17.11 ms`), Hybrid RRF = `0.4933 / 0.5900` (`54.17 ms`).

| Model | `Q → Context` (EM / F1) | `Context → Q` (EM / F1) | Δ EM (95% CI) | Δ F1 (95% CI) | $p_{\text{Holm-6}}$ (EM / F1) | Run IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `qwen3.5:4b` | `0.288 / 0.3760` | `0.272 / 0.3894` | `-0.016` (`[-0.082, +0.050]`) | `+0.0134` (`[-0.0432, +0.0700]`) | `1.0 / 1.0` | `53b3d40525e9`, `2dcab861a77d` |
| `llama3.2:3b` | `0.066 / 0.1098` | `0.190 / 0.2705` | `+0.124` (`[+0.060, +0.188]`) | `+0.1608` (`[+0.0942, +0.2266]`) | `0.0012 / 0.0006` | `4fddc05bc5bd`, `8740a7fec5e0` |
| `gemma3:4b` | `0.050 / 0.0967` | `0.126 / 0.2349` | `+0.076` (`[+0.030, +0.126]`) | `+0.1382` (`[+0.0903, +0.1890]`) | `0.0120 / 0.0006` | `9903fdc35871`, `ee0b7e906e19` |

**Takeaway:** The HotpotQA layout interaction replicates on harder 2–4 hop compositional QA: `llama3.2:3b` and `gemma3:4b` suffer severe `Q → Context` collapse and gain large, Holm-significant rescues under `Context → Q`, whereas `qwen3.5:4b` remains layout-invariant.

## 8. Parameter-Scale Replication: `qwen2.5:7b` (`v33`)

To test whether prompt-layout sensitivity disappears above 4B parameters, we evaluated `qwen2.5:7b` (7B, Ollama digest `845dbda0ea48`, `num_ctx = 12288`) on `hotpotqa_test` (`40-hard`, `n = 100`, 1,000 calls, `0.0%` errors; `data/empirical_results/v33_qwen7b_scale.json`).

| Layout | Mean EM | Mean F1 | 5-Bin EM (`0/25/50/75/100%`) | Edge-to-Mid Gap (EM) | Pos. Range (EM) | Run ID |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Q → Context` | `0.4000` | `0.5377` | `0.54 / 0.43 / 0.34 / 0.32 / 0.37` | `+0.115` | `0.220` | `4855932667da` |
| `Context → Q` | `0.4820` | `0.6150` | `0.52 / 0.48 / 0.44 / 0.43 / 0.54` | `+0.090` | `0.110` | `e500f5345b94` |

- **Paired `Context → Q` minus `Q → Context` (`B = 10,000`, `R = 10,000`):** EM **`+0.082`** (95% CI `[+0.014, +0.150]`, `p_holm_4 = 0.0448`), F1 **`+0.0773`** (95% CI `[+0.0210, +0.1331]`, `p_holm_4 = 0.0270`), Bin-100% EM **`+0.170`** (95% CI `[+0.070, +0.270]`, `p_holm_4 = 0.0148`), Edge-to-Mid Gap `-0.025` (`p_holm_4 = 0.6000`).
- **Takeaway:** Layout sensitivity persists at 7B, and model generation/post-training (`qwen3.5:4b` at `0.572` EM, layout-invariant) dominates raw parameter count (`qwen2.5:7b` at `0.400 → 0.482` EM).


## Prospective Confirmatory Study (`v34`, `hotpotqa_confirm`, `n = 200`)

Preregistered in `docs/CONFIRMATORY_PROTOCOL.md` prior to running inference on a zero-overlap validation subset (`indices[220:420]`, 6,000 calls, 0.0% errors, `40-hard`, `num_ctx=16384`). All **6/6 primary hypotheses** confirmed at the permutation floor (`p_holm_6 <= 0.0006`):

- `llama3.2:3b` (`Q -> Context` vs `Context -> Q`): EM `0.134 -> 0.346` (`+0.212`, 95% CI `[0.158, 0.265]`), F1 `0.2095 -> 0.4846` (`+0.2751`, `[0.2226, 0.3263]`).
- `gemma3:4b`: EM `0.105 -> 0.300` (`+0.195`, `[0.150, 0.241]`), F1 `0.1712 -> 0.4360` (`+0.2648`, `[0.2208, 0.3099]`).
- `qwen3.5:4b`: EM `0.473 -> 0.503` (`+0.030`), F1 `0.6206 -> 0.6603` (`+0.0397`); secondary `+-0.05` TOST (`S1/S2`) inconclusive (`p_tost_holm_2 = 0.3930`).
- Difference-in-Differences (F1): Llama vs Qwen `+0.2354` `[0.1677, 0.3026]`, Gemma vs Qwen `+0.2251` `[0.1618, 0.2892]` (`p_holm_6 <= 0.0006`).
- Audit file: `data/empirical_results/v34_confirmatory_n200.json`.


## Full 2x2 Question x Schema Factorial (`v35`, `hotpotqa_test`, `n = 100`)

Completes all 4 factorial cells (`Q_before/after` x `Schema_before/after`, `40-hard`, 4,000 calls, 0.0% errors):

- `llama3.2:3b` cells (EM / F1): `Q_before_S_before` `0.200 / 0.2694`, `Q_before_S_after` `0.242 / 0.3202`, `Q_after_S_before` `0.440 / 0.5819`, `Q_after_S_after` `0.424 / 0.5636`.
  - Question main effect: `+0.211` EM / `+0.2780` F1 (`p_holm_6 <= 0.0006`).
  - Schema main effect: `+0.013` EM / `+0.0162` F1 (both pass `+-0.05` TOST, `p_tost <= 0.0032`).
  - Q x S interaction: `-0.058` EM (`p_holm_6 = 0.0284`) / `-0.0691` F1 (`p_holm_6 = 0.0052`).
- `gemma3:4b` cells (EM / F1): `Q_before_S_before` `0.112 / 0.1776`, `Q_before_S_after` `0.102 / 0.1757`, `Q_after_S_before` `0.338 / 0.4648`, `Q_after_S_after` `0.356 / 0.4804`.
  - Question main effect: `+0.240` EM / `+0.2959` F1 (`p_holm_6 <= 0.0006`).
  - Schema main effect: `+0.004` EM / `+0.0069` F1 (both pass `+-0.05` TOST, `p_tost <= 0.0002`).
  - Q x S interaction: `+0.028` EM / `+0.0175` F1 (null, `p_holm_6 >= 0.84`).
- Audit file: `data/empirical_results/v35_2x2_q_schema_factorial.json`.


## Multi-Seed Non-Greedy Decoding Sensitivity (`v36`, `gemma3:4b`, `temperature = 0.3`, `n = 50`)

Tests whether the `Context -> Q` layout effect persists under non-greedy sampling across 3 independent seeds (`42, 101, 202`, `40-hard`, 1,500 calls, 0.0% errors):

- Seed 42: EM `0.1200 -> 0.4120` (`+0.2920`, `[0.176, 0.408]`), F1 `0.1850 -> 0.5127` (`+0.3277`, `[0.2208, 0.4307]`, `p_holm_6 <= 0.0006`).
- Seed 101: EM `0.1360 -> 0.3840` (`+0.2480`, `[0.132, 0.360]`), F1 `0.1832 -> 0.5253` (`+0.3421`, `[0.2395, 0.4388]`, `p_holm_6 <= 0.0006`).
- Seed 202: EM `0.1200 -> 0.4120` (`+0.2920`, `[0.188, 0.400]`), F1 `0.1963 -> 0.5322` (`+0.3359`, `[0.2375, 0.4341]`, `p_holm_6 <= 0.0006`).
- Pooled 3-seed case-clustered gain: `+0.2773` EM (seed SD `0.0254`, `[0.176, 0.380]`, `p <= 0.0001`), `+0.3352` F1 (seed SD `0.0072`, `[0.2475, 0.4198]`, `p <= 0.0001`).
- Matched-50 comparison vs greedy (`temperature = 0.0`: `+0.2120` EM / `+0.2306` F1): non-greedy sampling increases the layout gain by `+0.0653` EM (`p = 0.0196`) / `+0.1046` F1 (`p = 0.0005`).
- Audit file: `data/empirical_results/v36_multiseed_decoding.json`.


## Balanced 3x2 Length x Topicality Factorial (`v37`, `gemma3:4b`, `Q -> Context`, `n = 100`)

Crosses `{10, 20, 40}` chunks x `{Pure Neutral (0 hard), Topical Hard}` on `hotpotqa_test` (`n = 100`, `num_ctx = 16384`):

- Cells (EM / F1): `10-pure-neutral` `0.332 / 0.4619`, `10-hard` `0.270 / 0.3702`, `20-pure-neutral` `0.250 / 0.3315`, `20-hard` `0.192 / 0.2620`, `40-pure-neutral` `0.208 / 0.2784`, `40-hard` `0.112 / 0.1776`.
- Length main effect (`40 vs 10`): `-0.141` EM / `-0.1881` F1 (`p_holm_9 <= 0.0009`).
- Topicality main effect (`Hard vs 0-Hard Neutral`): `-0.072` EM (`p_holm_9 = 0.0032`) / `-0.0873` F1 (`p_holm_9 <= 0.0009`).
- Length x Topicality interaction: null (`-0.034` EM, `p = 0.404`; `-0.0090` F1, `p = 0.797`), confirming additive length dilution and topical competition.
- Audit file: `data/empirical_results/v37_balanced_3x2_factorial.json`.
