"""Compare page: side-by-side comparison of completed runs across models and strategies."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from positionscope.evaluation import compute_grouped_summaries, paired_condition_comparison
from positionscope.reporting import make_context_length_chart, make_position_metric_chart
from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Compare — PositionScope AI", page_icon="⚖️", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Compare Experiments",
    "Compare models, context construction strategies, and context lengths across compatible runs.",
)

runs = repo.list_experiment_runs()
if len(runs) < 1:
    st.info("Run at least one experiment first to compare strategies or models.")
    st.stop()

selected_run_ids = st.multiselect(
    "Select Runs to Compare",
    options=[r.run_id for r in runs],
    default=[r.run_id for r in runs[: min(2, len(runs))]],
    format_func=lambda rid: next(
        (f"{r.experiment_name} ({r.provider}/{r.model}, {r.dataset_id}, {r.created_at[:10]})" for r in runs if r.run_id == rid),
        rid,
    ),
)

if not selected_run_ids:
    st.info("Select one or more runs above.")
    st.stop()

selected_runs = [r for r in runs if r.run_id in selected_run_ids]
datasets_used = {r.dataset_id for r in selected_runs}
modes_used = {r.evaluation_mode for r in selected_runs}

if len(datasets_used) > 1:
    st.error(
        f"Selected runs use different datasets ({', '.join(sorted(datasets_used))}). "
        "Comparisons across different datasets are not apples-to-apples."
    )
if len(modes_used) > 1:
    st.warning(
        f"Selected runs mix evaluation modes ({', '.join(sorted(modes_used))}). "
        "Interpret Controlled Oracle and End-to-End RAG runs separately."
    )

combined_results = []
for rid in selected_run_ids:
    combined_results.extend(repo.get_results_for_run(rid))

if not combined_results:
    st.warning("No test case results found in the selected runs.")
    st.stop()

color_dim = st.radio(
    "Group Chart Curves By",
    options=["strategy", "model"],
    horizontal=True,
)

c1, c2 = st.columns(2)
fig_pos = make_position_metric_chart(
    combined_results,
    metric="answer_exact_match",
    color_by=color_dim,
    title=f"Exact Match by Position Bin (grouped by {color_dim})",
)
fig_f1 = make_position_metric_chart(
    combined_results,
    metric="answer_f1",
    color_by=color_dim,
    title=f"Token F1 by Position Bin (grouped by {color_dim})",
)
if fig_pos is not None:
    c1.plotly_chart(fig_pos, use_container_width=True)
if fig_f1 is not None:
    c2.plotly_chart(fig_f1, use_container_width=True)

fig_len = make_context_length_chart(combined_results, metric="answer_exact_match", color_by=color_dim)
if fig_len is not None:
    st.plotly_chart(fig_len, use_container_width=True)

st.markdown("### Aggregate Comparison Table")
st.caption(
    "Note: Numerical differences across small sample sizes should not be interpreted as statistically "
    "significant without an appropriate paired statistical test."
)
grouped = compute_grouped_summaries(combined_results)
st.dataframe(
    pd.DataFrame(
        [
            {
                "Model": g["model"],
                "Strategy": g["strategy"],
                "Pipeline": g["pipeline_type"],
                "Chunks": g["context_length_chunks"],
                "N": g["n_observations"],
                "Mean EM": g["mean_em"],
                "Mean F1": g["mean_f1"],
                "Edge-Mid Gap (EM)": g["edge_to_middle_gap_em"] if g["edge_to_middle_gap_em"] is not None else "N/A",
                "Pos Range (EM)": g["position_range_em"] if g["position_range_em"] is not None else "N/A",
                "Mean Latency (ms)": g["mean_latency_ms"],
                "Total Tokens": g["total_tokens"],
            }
            for g in grouped
        ]
    ),
    use_container_width=True,
    hide_index=True,
)

st.markdown("### Paired Statistical Comparison & 95% Bootstrap CIs")
st.caption(
    "Compares two conditions paired on identical cases using exact McNemar's test (binary EM), "
    "paired sign-flip permutation test (Token F1), and 1,000-resample 95% bootstrap confidence intervals."
)
cond_labels = sorted({f"{r.model} | {r.strategy}" for r in combined_results})
if len(cond_labels) >= 2:
    sc1, sc2 = st.columns(2)
    cond_a = sc1.selectbox("Baseline Condition (A)", options=cond_labels, index=0)
    cond_b = sc2.selectbox("Comparison Condition (B)", options=cond_labels, index=1)
    grp_a = [r for r in combined_results if f"{r.model} | {r.strategy}" == cond_a]
    grp_b = [r for r in combined_results if f"{r.model} | {r.strategy}" == cond_b]
    stat = paired_condition_comparison(grp_a, grp_b, label_a=cond_a, label_b=cond_b)
    if stat.get("n_paired", 0) == 0:
        st.info(stat.get("warning", "No paired cases available."))
    else:
        if stat.get("warning"):
            st.warning(stat["warning"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Paired Observations (n)", stat["n_paired"])
        k2.metric("Delta EM (B - A)", f"{stat['delta_em_b_minus_a']:+.3f}")
        k3.metric(f"EM p-value ({stat['em_test']})", f"{stat['em_p_value']:.4f}")
        k4.metric("F1 p-value (permutation)", f"{stat['f1_p_value']:.4f}")
        em_ci = stat["delta_em_ci95"]
        f1_ci = stat["delta_f1_ci95"]
        em_ci_txt = f"[{em_ci[0]:+.3f}, {em_ci[1]:+.3f}]" if em_ci else "Suppressed (n < 10)"
        f1_ci_txt = f"[{f1_ci[0]:+.3f}, {f1_ci[1]:+.3f}]" if f1_ci else "Suppressed (n < 10)"
        st.write(
            f"**95% Bootstrap CI (Delta EM):** `{em_ci_txt}`  |  "
            f"**95% Bootstrap CI (Delta F1):** `{f1_ci_txt}`  |  "
            f"**Pairing:** `{stat['pairing_mode']}`"
        )
else:
    st.info("Select runs containing at least two distinct (model, strategy) conditions to run paired statistical tests.")
