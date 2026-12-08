"""Run Experiments page: configure, plan, verify provider health, and run experiments."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from positionscope.experiments import ExperimentRunner, build_smoke_test_config, plan_experiment
from positionscope.providers import create_provider
from positionscope.schemas import ExperimentConfig
from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Run Experiments — PositionScope AI", page_icon="🧪", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Run Experiments",
    "Configure Controlled Oracle or End-to-End BM25 RAG experiments with live progress and incremental SQLite persistence.",
)

datasets = repo.list_datasets()
if not datasets:
    st.warning("No datasets found. Visit **Datasets** first to generate or import one.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    experiment_name = st.text_input("Experiment Name", value="position_sensitivity_study")
    dataset_id = st.selectbox(
        "Dataset",
        options=[d.dataset_id for d in datasets],
        format_func=lambda did: next((f"{d.name} ({d.case_count} cases)" for d in datasets if d.dataset_id == did), did),
    )
    evaluation_mode = st.selectbox(
        "Evaluation Mode",
        options=["controlled_oracle", "end_to_end_rag"],
        format_func=lambda m: (
            "Mode A — Controlled / Oracle-Context (Isolate Position Bias)"
            if m == "controlled_oracle"
            else "Mode B — End-to-End BM25 Retrieval + Generation"
        ),
    )
    provider_name = st.selectbox(
        "LLM Provider",
        options=["mock", "ollama", "openai_compatible"],
        format_func=lambda p: {
            "mock": "Mock Provider (Offline deterministic demo / CI)",
            "ollama": "Ollama (Local LLM HTTP API)",
            "openai_compatible": "OpenAI-Compatible Chat Completions API",
        }[p],
    )
    default_model = {
        "mock": "mock-position-v1",
        "ollama": cfg.ollama_default_model,
        "openai_compatible": cfg.openai_default_model,
    }[provider_name]
    model_name = st.text_input("Model Identifier", value=default_model)

with col2:
    context_lengths = st.multiselect(
        "Context Lengths (chunks)",
        options=[5, 10, 15, 20, 25, 40],
        default=[5, 10],
    )
    position_bins = st.multiselect(
        "Target Position Bins (%)",
        options=[0, 25, 50, 75, 100],
        default=[0, 25, 50, 75, 100],
        disabled=(evaluation_mode == "end_to_end_rag"),
        help="Target evidence midpoint percentage in Controlled Mode (0%=start, 50%=middle, 100%=end).",
    )
    strategy_options = [
        "baseline_order",
        "oracle_relevance_first" if evaluation_mode == "controlled_oracle" else "relevance_first",
        "balanced_edge",
        "random_order",
        "hierarchical",
    ]
    strategies = st.multiselect(
        "Context Construction Strategies",
        options=strategy_options,
        default=["baseline_order", "balanced_edge"],
        help="Hierarchical runs a separate multi-stage extraction pipeline and is reported separately.",
    )
    p1, p2, p3 = st.columns(3)
    max_cases = p1.number_input("Max Cases", min_value=1, max_value=200, value=5)
    seed = p2.number_input("Random Seed", min_value=0, max_value=999999, value=cfg.default_seed)
    temperature = p3.number_input("Temperature", min_value=0.0, max_value=1.0, value=cfg.default_temperature, step=0.1)
    m1, m2 = st.columns(2)
    max_output_tokens = m1.number_input("Max Output Tokens", min_value=64, max_value=2048, value=cfg.default_max_tokens, step=64)
    max_workers = m2.slider("Concurrent Workers", min_value=1, max_value=8, value=1, help="1 = sequential (safest for rate limits); >1 uses bounded thread pool.")

retrieval_method = "bm25"
retrieval_top_k = None
use_reranker = False
if evaluation_mode == "end_to_end_rag":
    r1, r2, r3 = st.columns(3)
    retrieval_method = r1.selectbox(
        "Retrieval Method",
        options=["bm25", "tfidf_cosine", "dense", "hybrid"],
        format_func=lambda m: {
            "bm25": "BM25 (Lexical Okapi BM25)",
            "tfidf_cosine": "TF-IDF Cosine (Deterministic Lexical Vector)",
            "dense": "Neural Dense (SentenceTransformers + FAISS, fallback TF-IDF)",
            "hybrid": "Hybrid (BM25 + Dense via RRF)",
        }[m],
    )
    retrieval_top_k = r2.number_input(
        "Top-K Retrieved Chunks",
        min_value=1,
        max_value=50,
        value=max(context_lengths) if context_lengths else 10,
    )
    use_reranker = r3.checkbox(
        "Enable Passage Reranker",
        value=False,
        help="Re-scores top candidate passages by query coverage & phrase overlap before context assembly.",
    )

if not context_lengths or not strategies or not position_bins:
    st.warning("Select at least one context length, position bin, and strategy to view the experiment plan.")
    st.stop()

exp_config = ExperimentConfig(
    experiment_name=experiment_name.strip() or "unnamed_experiment",
    dataset_id=dataset_id,
    evaluation_mode=evaluation_mode,
    provider=provider_name,
    model=model_name.strip() or default_model,
    temperature=float(temperature),
    max_output_tokens=int(max_output_tokens),
    context_lengths=[int(x) for x in context_lengths],
    position_bins=[int(x) for x in position_bins],
    strategies=strategies,
    random_seed=int(seed),
    max_cases=int(max_cases),
    retrieval_method=retrieval_method,
    retrieval_top_k=int(retrieval_top_k) if retrieval_top_k is not None else None,
    use_reranker=bool(use_reranker),
    max_workers=int(max_workers),
)

cases = repo.get_cases_for_dataset(dataset_id)
chunks = repo.get_chunks_for_dataset(dataset_id)
plan = plan_experiment(exp_config, cases, chunks)

st.markdown("### Pre-Run Plan & Cost / Call Estimate")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected Cases", plan.selected_case_count)
k2.metric("Test Conditions", plan.total_conditions)
k3.metric("Planned Model Calls", plan.estimated_model_calls)
k4.metric("Est. Prompt Tokens", f"{plan.estimated_prompt_tokens:,}")

for w in plan.warnings:
    st.warning(w)
for e in plan.errors:
    st.error(e)

b1, b2, b3 = st.columns(3)
if b1.button("Check Provider Connectivity"):
    prov = create_provider(provider_name, cfg)
    ok, msg = prov.check_health(model=exp_config.model)
    if ok:
        st.success(msg)
    else:
        st.error(msg)


def _execute_run(run_cfg: ExperimentConfig) -> None:
    prov = create_provider(run_cfg.provider, cfg)
    ok, msg = prov.check_health(model=run_cfg.model)
    if not ok:
        st.error(f"Provider check failed: {msg}")
        return

    progress_bar = st.progress(0.0)
    status_placeholder = st.empty()

    def _on_progress(done: int, total: int, last_res) -> None:
        progress_bar.progress(min(1.0, done / max(total, 1)))
        if last_res is not None:
            status_placeholder.caption(
                f"Completed {done}/{total} | Last: `{last_res.case_id}` ({last_res.strategy}, "
                f"pos={last_res.requested_position}%, EM={last_res.answer_exact_match}, status={last_res.status})"
            )

    runner = ExperimentRunner(repo, prov)
    with st.spinner("Running experiment and persisting results incrementally to SQLite..."):
        run_rec, results = runner.run(run_cfg, on_progress=_on_progress)

    st.success(
        f"Run `{run_rec.run_id}` finished with status `{run_rec.status}` "
        f"({run_rec.completed_count} conditions, {run_rec.error_count} errors). "
        "Open **Results** to inspect charts and export data."
    )


if b2.button("Run Smoke Test (2 cases)", disabled=not plan.is_valid):
    smoke_cfg = build_smoke_test_config(exp_config)
    _execute_run(smoke_cfg)

if b3.button("Start Full Experiment", type="primary", disabled=not plan.is_valid):
    _execute_run(exp_config)
