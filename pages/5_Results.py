"""Results page: position-wise charts, bias gap cards, failure breakdown, filters, and export."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from positionscope.evaluation import (
    compute_error_analysis_by_category,
    compute_grouped_summaries,
    compute_operational_metrics,
    compute_position_bias_summary,
    compute_position_x_length_interaction,
)
from positionscope.reporting import (
    generate_pdf_report_bytes,
    make_category_error_chart,
    make_context_length_chart,
    make_failure_breakdown_chart,
    make_position_metric_chart,
    make_position_x_length_chart,
    results_to_csv_string,
    results_to_json_string,
)
from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Results — PositionScope AI", page_icon="📊", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Experiment Results",
    "Inspect position-wise accuracy curves, edge-to-middle bias gaps, failure categories, and export reproducible records.",
)

runs = repo.list_experiment_runs()
if not runs:
    st.info("No completed experiments yet. Visit **Run Experiments** to run a smoke test or full study.")
    st.stop()

run_id = st.selectbox(
    "Select Experiment Run",
    options=[r.run_id for r in runs],
    format_func=lambda rid: next(
        (
            f"{r.experiment_name} | {r.provider}/{r.model} | {r.evaluation_mode} | {r.created_at[:19]} ({r.status})"
            for r in runs
            if r.run_id == rid
        ),
        rid,
    ),
)

run = next(r for r in runs if r.run_id == run_id)
all_results = repo.get_results_for_run(run_id)

if run.provider == "mock":
    st.warning(
        "**Synthetic Mock Output:** This run used `MockLLMProvider`. Use it only to verify workflow and charts — "
        "do not report mock outputs as real LLM position-bias findings."
    )

digest_part = f" | Digest: `{str(run.model_digest)[:16]}`" if run.model_digest else ""
st.caption(
    f"Run ID: `{run.run_id}` | Dataset: `{run.dataset_id}` | Mode: `{run.evaluation_mode}` | "
    f"Prompt: `{run.prompt_version}` (`{run.prompt_hash}`){digest_part} | Records: {len(all_results)}"
)

if not all_results:
    st.warning("This run has no saved test case results yet.")
    st.stop()

# Filters
f1, f2, f3 = st.columns(3)
avail_strats = sorted({r.strategy for r in all_results})
avail_lens = sorted({r.context_length_chunks for r in all_results})
sel_strats = f1.multiselect("Filter Strategies", options=avail_strats, default=avail_strats)
sel_lens = f2.multiselect("Filter Context Lengths", options=avail_lens, default=avail_lens)
only_errors = f3.checkbox("Show Errors / Parse Failures Only", value=False)

filtered = [
    r
    for r in all_results
    if r.strategy in sel_strats
    and r.context_length_chunks in sel_lens
    and (not only_errors or r.status != "completed" or r.parse_status == "parse_error")
]

ops = compute_operational_metrics(filtered, pricing_per_million=cfg.provider_pricing)
pos_sum = compute_position_bias_summary(filtered)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Mean Exact Match", f"{ops['mean_em']:.3f}" if ops["mean_em"] is not None else "N/A")
m2.metric("Mean Token F1", f"{ops['mean_f1']:.3f}" if ops["mean_f1"] is not None else "N/A")
m3.metric(
    "Edge-to-Middle Gap (EM)",
    f"{pos_sum['edge_to_middle_gap_em']:+.3f}" if pos_sum["edge_to_middle_gap_em"] is not None else "N/A",
    help="Mean(0% EM, 100% EM) minus 50% EM. Positive values indicate edge advantage over middle.",
)
m4.metric(
    "Position Range (EM)",
    f"{pos_sum['position_range_em']:.3f}" if pos_sum["position_range_em"] is not None else "N/A",
    help="Max populated position-bin EM minus min populated position-bin EM.",
)
m5.metric(
    "Median Latency",
    f"{ops['median_latency_ms']:.1f} ms" if ops["median_latency_ms"] is not None else "N/A",
)

o1, o2, o3, o4, o5 = st.columns(5)
o1.metric("Total Tokens", f"{ops['total_tokens']:,}")
o2.metric("Model Calls", ops["total_model_calls"])
o3.metric("Strict JSON Rate", f"{ops['strict_json_rate'] * 100:.1f}%", help="Fraction of calls returning valid strict or fenced JSON.")
o4.metric("Recovered / Parse Err", f"{ops['truncated_recovered_rate'] * 100:.1f}% / {ops['parse_error_rate'] * 100:.1f}%")
o5.metric(
    "Est. Cost (USD)",
    f"${ops['estimated_cost_usd']:.4f}" if ops["estimated_cost_usd"] is not None else "Not configured",
)

# Charts
ch1, ch2 = st.columns(2)
fig_em = make_position_metric_chart(filtered, metric="answer_exact_match", title="Exact Match by Actual Position Bin")
fig_f1 = make_position_metric_chart(filtered, metric="answer_f1", title="Token F1 by Actual Position Bin")
if fig_em is not None:
    ch1.plotly_chart(fig_em, use_container_width=True)
if fig_f1 is not None:
    ch2.plotly_chart(fig_f1, use_container_width=True)

ch3, ch4 = st.columns(2)
fig_len = make_context_length_chart(filtered, metric="answer_exact_match")
fig_fail = make_failure_breakdown_chart(filtered)
if fig_len is not None:
    ch3.plotly_chart(fig_len, use_container_width=True)
if fig_fail is not None:
    ch4.plotly_chart(fig_fail, use_container_width=True)

# Position x Context-Length Interaction & Error Analysis by Question Category
interaction = compute_position_x_length_interaction(filtered)
if len(interaction["by_context_length"]) >= 2:
    st.markdown("### Position × Context-Length Interaction")
    fig_inter = make_position_x_length_chart(filtered, metric="answer_exact_match")
    if fig_inter is not None:
        st.plotly_chart(fig_inter, use_container_width=True)
    inter_rows = [
        {
            "Chunks": r["context_length_chunks"],
            "N": r["n_observations"],
            "Mean EM": r["mean_em"],
            "0% EM": r["em_by_bin"].get(0),
            "50% EM": r["em_by_bin"].get(50),
            "100% EM": r["em_by_bin"].get(100),
            "Edge-Mid Gap (EM)": r["edge_to_middle_gap_em"],
            "End Decay (0%-100%)": r["end_decay_em"],
        }
        for r in interaction["by_context_length"]
    ]
    st.dataframe(pd.DataFrame(inter_rows), use_container_width=True, hide_index=True)

cat_rows = compute_error_analysis_by_category(filtered)
if cat_rows:
    st.markdown("### Error Analysis by Question Category")
    c1, c2 = st.columns([1.2, 1.0])
    fig_cat = make_category_error_chart(filtered)
    if fig_cat is not None:
        c1.plotly_chart(fig_cat, use_container_width=True)
    c2.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

# Grouped Summary Table (separating single_pass vs hierarchical)
st.markdown("### Grouped Summary (Single-Pass vs. Hierarchical Pipelines)")
grouped = compute_grouped_summaries(filtered)
if grouped:
    summary_rows = []
    for g in grouped:
        row = {
            "Model": g["model"],
            "Strategy": g["strategy"],
            "Pipeline": g["pipeline_type"],
            "Chunks": g["context_length_chunks"],
            "N": g["n_observations"],
            "Mean EM": g["mean_em"],
            "Mean F1": g["mean_f1"],
            "Edge-Mid Gap (EM)": g["edge_to_middle_gap_em"] if g["edge_to_middle_gap_em"] is not None else "N/A",
            "Pos Range (EM)": g["position_range_em"] if g["position_range_em"] is not None else "N/A",
            "Calls": g["total_model_calls"],
            "Tokens": g["total_tokens"],
        }
        summary_rows.append(row)
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# Exports
st.markdown("### Export Reproducible Results")
e1, e2, e3 = st.columns(3)
e1.download_button(
    "Download Raw Results (CSV)",
    data=results_to_csv_string(filtered),
    file_name=f"{run.run_id}_results.csv",
    mime="text/csv",
)
e2.download_button(
    "Download Full Run Bundle (JSON)",
    data=results_to_json_string(run, filtered, pricing_per_million=cfg.provider_pricing),
    file_name=f"{run.run_id}_bundle.json",
    mime="application/json",
)
e3.download_button(
    "Download PDF Experiment Report",
    data=generate_pdf_report_bytes(run, filtered, pricing_per_million=cfg.provider_pricing),
    file_name=f"{run.run_id}_report.pdf",
    mime="application/pdf",
)

# Per-case inspector
st.markdown("### Per-Case Results")
case_df = pd.DataFrame(
    [
        {
            "result_id": r.result_id,
            "case_id": r.case_id,
            "strategy": r.strategy,
            "chunks": r.context_length_chunks,
            "req_pos%": r.requested_position,
            "act_pos%": round(r.actual_position * 100, 1) if r.actual_position is not None else None,
            "EM": r.answer_exact_match,
            "F1": r.answer_f1,
            "recall@k": r.retrieval_recall_at_k,
            "predicted": r.predicted_answer[:80],
            "gold": r.gold_answer[:80],
            "parse": r.parse_status,
            "status": r.status,
        }
        for r in filtered
    ]
)
st.dataframe(case_df, use_container_width=True, hide_index=True)

if filtered:
    with st.expander("Inspect Raw Response & Context for a Test Case"):
        inspect_rid = st.selectbox("Select Result ID", options=[r.result_id for r in filtered])
        item = next(r for r in filtered if r.result_id == inspect_rid)
        st.write(f"**Question:** {item.question}")
        st.write(f"**Predicted Answer:** `{item.predicted_answer}` | **Gold Answer:** `{item.gold_answer}`")
        st.write(f"**Predicted Evidence:** {item.predicted_evidence_ids} | **Gold Evidence:** {item.gold_evidence_ids}")
        if item.error_message:
            st.error(f"Error ({item.error_type}): {item.error_message}")
        st.code(item.raw_response or "(no raw response)", language="json")
