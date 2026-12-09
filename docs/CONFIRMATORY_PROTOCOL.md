# Prospective Confirmatory Protocol (P0-2): Independent HotpotQA Query-Placement & Cross-Family Interaction Study

**Status:** FROZEN BEFORE DATA COLLECTION (verified by Git commit timestamp prior to any `hotpotqa_confirm` inference run).

## 1. Independent Sample Specification
- **Source:** `hotpotqa/hotpot_qa` (`distractor`, `split="validation"`, shuffled with `random.Random(42)`).
- **Zero-Overlap Partition:** `indices[0:20]` = `hotpotqa_dev`, `indices[20:220]` = `hotpotqa_test` (prior exploratory/primary splits), **`indices[220:420]` = `hotpotqa_confirm` (`n = 200` independent cases)**.
- **Overlap Assertion:** `scripts/prepare_hotpotqa_confirmatory.py` asserts `len(set(confirm_ids) & set(existing_ids)) == 0`.
- **Corpus:** 10,000 unique passages built from `indices[220:]` with up to 45 candidate hard negatives per case (38 sampled at `40-hard`).

## 2. Models & Frozen Runtime Controls
- **Models (all `Q4_K_M`, Ollama `0.40.21`):** `llama3.2:3b`, `gemma3:4b`, `qwen3.5:4b`.
- **Condition:** `40-hard` (`--context-lengths 40 --strategies baseline_order --distractor-mode hard_negative`), 5 standardized bins (`0, 25, 50, 75, 100`), `n = 200` cases (1,000 calls/run, 6,000 calls total).
- **Templates:** `default` (`Q -> Context`) vs. `json_q_after` (`Context -> Q`).
- **Fixed Runtime:** `temperature = 0.0`, `seed = 42`, `max_output_tokens = 256`, `format = "json"`, `think = False`, `num_ctx = 16384`.

## 3. Primary Confirmatory Hypothesis Family (m = 6, Holm-Bonferroni, alpha = 0.05)
All tests cluster at `case_id` (`n = 200`), using `B = 10,000` paired bootstrap resamples and `R = 10,000` paired sign-flip permutations:
1. **H1a (Llama EM):** `mean(EM_CtoQ - EM_QtoC) > 0` on `llama3.2:3b`.
2. **H1b (Llama F1):** `mean(F1_CtoQ - F1_QtoC) > 0` on `llama3.2:3b`.
3. **H2a (Gemma EM):** `mean(EM_CtoQ - EM_QtoC) > 0` on `gemma3:4b`.
4. **H2b (Gemma F1):** `mean(F1_CtoQ - F1_QtoC) > 0` on `gemma3:4b`.
5. **H3a (Llama vs. Qwen Interaction, F1 DiD):** `mean(DeltaF1_Llama - DeltaF1_Qwen) > 0`.
6. **H3b (Gemma vs. Qwen Interaction, F1 DiD):** `mean(DeltaF1_Gemma - DeltaF1_Qwen) > 0`.

## 4. Secondary Equivalence Check (m = 2, Holm-Bonferroni)
- **S1/S2 (Qwen Layout Invariance):** `qwen3.5:4b` `Context -> Q` minus `Q -> Context` within `+/- 0.05` TOST (`alpha = 0.05`, 90% paired bootstrap CI) on EM and F1.

## 5. Stopping & Reporting Rule
All 6 runs will be reported regardless of outcome. Zero prompt modifications, case exclusions, or post-hoc model swaps are permitted after this commit.
