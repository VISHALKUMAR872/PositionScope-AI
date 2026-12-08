# Documented Statistical Analysis Plan (`v19`)

**Status:** Documented analysis plan specifying estimands, bootstrap/permutation procedures, TOST equivalence margins, and falsification rules (documented after the initial 3-cell `n = 50` pilot and prior to the `n = 200` three-family expansion).  
**Repository:** PositionScope AI  
**Prompt Template:** `v1.1` (QA hash `3cf0327b1574dd39`; closed-book template defined in `src/positionscope/experiments/prompts.py`)  
**Decoding & Context Controls:** `temperature = 0.0`, `seed = 42`, `max_output_tokens = 256`, `format = "json"`, `think = False`, `num_ctx = 16384` (fixed across all context lengths and strategies).

---

## 1. Study Scope & Experimental Matrix

### 1.1 Dataset & Sample Size
- **Benchmark:** Held-out `hotpotqa_test` (`n = 200` independent multi-hop QA cases, up to `45` candidate hard-negative distractors stored per case (`38` used in `40`-chunk hard-negative conditions alongside `2` gold passages), `10,000`-passage corpus).
- **Phase 1 (Pilot Controls & Natural-vs-Synthetic Factorial on `n = 50`):**
  1. `closed_book` (0-context parametric floor; 1 call/case = 50 calls/model).
  2. `gold_only` (2-chunk oracle ceiling, 0 distractors; 1 call/case = 50 calls/model).
  3. **Hard-Negative × Filler-Type Design at 40 chunks (250 calls/model per cell):**
     - *Current status:* 3-cell stepped ablation completed (`0-hard natural`, `8-hard natural`, `8-hard synthetic`); adding the 4th cell (`0-hard synthetic`, `--distractor-mode neutral_filler --max-hard-distractors 0`) completes the full 2×2 factorial (`hard_negatives ∈ {0, 8} × filler_type ∈ {natural, synthetic}`).
     - `40_hard`: 8 base hard negatives + 30 additional hard negatives.
     - `40_neutral`: same 8 base hard negatives + 30 token-matched synthetic filler chunks (`--distractor-mode neutral_filler --max-hard-distractors 8`).
     - `40_low_relevance_matched8`: **exact same 8 base hard negatives + 30 token-matched natural low-overlap Wikipedia passages** (`--distractor-mode low_relevance_padding --max-hard-distractors 8`).
     - `40_low_relevance_0hard`: 0 hard negatives + 38 natural low-overlap Wikipedia passages (`--distractor-mode low_relevance_padding`).
     - `40_neutral_0hard` *(4th factorial cell)*: 0 hard negatives + 38 token-matched synthetic filler chunks (`--distractor-mode neutral_filler --max-hard-distractors 0`).
- **Phase 2 (Scaled Multi-Family Expansion, `n = 150–200`):**
  - Scale `closed_book`, `gold_only`, `baseline_order` (`10, 40` hard negative), `40_neutral`, and `40_low_relevance_matched8` to `n = 150–200` paired cases across additional VRAM-matched model families (e.g., `gemma3:4b`, `phi4-mini`).

---

## 2. Exact Normalization Formula & Paired Bootstrap Procedure

### 2.1 Ceiling-Normalized Ratio-of-Means Estimand
All inference is clustered at the **case level** (`case_id`, averaging repeated position bins to one scalar $Y_{i, m, c}$ per case before pairing). For model $m$ and condition $c$:
$$\hat{N}_{m, c} = \frac{\bar{Y}_{m, c} - \bar{Y}_{m, \text{CB}}}{\bar{Y}_{m, \text{GO}} - \bar{Y}_{m, \text{CB}}}$$
where $\bar{Y}_{m, c} = \frac{1}{n}\sum_{i=1}^n Y_{i, m, c}$, $\bar{Y}_{m, \text{CB}}$ is the `closed_book` mean, and $\bar{Y}_{m, \text{GO}}$ is the `gold_only` mean over the identical $n$ cases.

### 2.2 Paired Case-Clustered Bootstrap Procedure (`B = 10,000`, `seed = 42`)
1. On each resample $b = 1, \dots, 10000$, draw $n$ case indices $i_1^*, \dots, i_n^* \sim \text{Uniform}\{1, \dots, n\}$ with replacement.
2. Compute $(\bar{Y}_{m, c}^{(b)}, \bar{Y}_{m, \text{CB}}^{(b)}, \bar{Y}_{m, \text{GO}}^{(b)})$ over those **exact same** resampled case indices (preserving within-case correlation across conditions).
3. Evaluate $\hat{N}_{m, c}^{(b)} = (\bar{Y}_{m, c}^{(b)} - \bar{Y}_{m, \text{CB}}^{(b)}) / (\bar{Y}_{m, \text{GO}}^{(b)} - \bar{Y}_{m, \text{CB}}^{(b)})$; any draw with $|\bar{Y}_{m, \text{GO}}^{(b)} - \bar{Y}_{m, \text{CB}}^{(b)}| \le 10^{-9}$ is skipped and logged in `degenerate_bootstrap_draws`.
4. Take the 2.5th and 97.5th percentiles of $\{\hat{N}_{m, c}^{(b)}\}$ as the 95% CI.
5. **Direct Cross-Model Inference (`paired_cross_model_ceiling_comparison`):** Never substitute visual CI overlap for hypothesis testing. On each draw $b$, resample identical case indices across **both** Model A and Model B simultaneously, compute $D^{(b)} = \hat{N}_{B, c}^{(b)} - \hat{N}_{A, c}^{(b)}$, report the 95% CI and two-sided bootstrap p-value $p = 2 \min(P(D^* \le 0), P(D^* \ge 0))$, and apply Holm–Bonferroni correction across the family of conditions.
6. **Interpreting `> 1.0` and `< 0.0` Values:** Because $\bar{Y}_{m, c}$ averages 5 position bins while $\bar{Y}_{m, \text{GO}}$ and $\bar{Y}_{m, \text{CB}}$ are single-call estimates on finite $n$, sampling variance (or small formatting/anchoring gains) can yield $\hat{N} > 1.0$. Conversely, when long-context performance degrades down to the parametric floor ($\bar{Y}_{m, c} \approx \bar{Y}_{m, \text{CB}}$), bootstrap draws with $\bar{Y}_{m, c}^{(b)} < \bar{Y}_{m, \text{CB}}^{(b)}$ legitimately cross `0.0`, indicating that context gain over closed-book memory is no longer distinguishable from zero.

---

## 3. Proper TOST Equivalence Testing (`tost_paired_equivalence`)

Two-sided difference p-values (`p_two_sided_diff`) are **never** interpreted as evidence of equivalence. To test practical equivalence within `[-δ, +δ]` ($\delta = 0.05$ F1/EM, $\alpha = 0.05$):
- **Lower one-sided test** ($H_{01}: \mu \le -\delta$ vs. $H_{11}: \mu > -\delta$): one-sided p-value `p_lower`.
- **Upper one-sided test** ($H_{02}: \mu \ge +\delta$ vs. $H_{12}: \mu < +\delta$): one-sided p-value `p_upper`.
- **TOST p-value:** $p_{\text{TOST}} = \max(p_{\text{lower}}, p_{\text{upper}})$, paired with the **90% percentile bootstrap CI** (`ci90`, corresponding to two one-sided $\alpha = 0.05$ tests).
- Equivalence is declared **iff** $p_{\text{TOST}} < \alpha_{\text{eff}}$ and the corresponding $(1 - 2\alpha_{\text{eff}})$ CI lies strictly inside `(-0.05, +0.05)`.
- **Explicit TOST Correction-Family Policy:**
  - **Primary Documented Check (Unadjusted Per-Model Gate, $\alpha = 0.05$, 90% CI):** Each model's matched natural-vs-synthetic F1 contrast (`lowr_matched8 − neut8`) is evaluated individually at $\alpha = 0.05$ as a standalone validity gate for that model's synthetic-filler arm.
  - **Multi-Contrast / Multi-Metric Family (Holm–Bonferroni FWER, $m = 4$ tests per contrast family: 2 models × 2 metrics EM/F1):** Whenever claiming cross-model or multi-metric equivalence jointly, Holm–Bonferroni adjustment is applied to the $m = 4$ TOST p-values (`p_tost_holm_4`), and both raw `p_tost` and family-adjusted `p_tost_holm` are reported side-by-side.

---

## 4. Hardware, Execution Allocation & Throughput Reporting

Every run logs:
- Host OS/CPU/GPU/VRAM (`nvidia-smi`) in `model_metadata["hardware"]`.
- Live Ollama `/api/ps` GPU vs. CPU memory split (`size_bytes`, `size_vram_bytes`, `vram_fraction`, `execution_mode`, `context_length_loaded`) in `model_metadata["runtime_allocation"]`.
- Full percentile distributions (`min, P10, P25, P50, mean, P75, P90, P95, max`) for `prefill_tok_per_sec`, `decode_tok_per_sec`, and `latency_ms` via `summarize_throughput_distribution()`.

---

## 5. Falsification & Retraction Criteria

1. **Synthetic-Filler Artifact Falsification:** If `40_low_relevance_matched8` differs from `40_neutral` by `|ΔF1| > 0.05` (failing TOST equivalence) *and* eliminates or reverses the `Llama − Qwen` neutral-expansion interaction, then synthetic `neutral_filler` will be retracted as a boilerplate artifact and replaced by `40_low_relevance_matched8`.
2. **Parametric-Floor Confound Falsification:** If direct paired cross-model inference (`paired_cross_model_ceiling_comparison`) shows `p_holm > 0.05` on ceiling-normalized F1 across all 40-chunk conditions, differential long-context robustness claims will be downgraded to baseline capability scaling.
3. **Sample-Size / Generalization Failure:** If scaling to `n = 150–200` yields `p_holm > 0.05` on the primary cross-model interaction, the effect will be reported as non-replicated / inconclusive.
