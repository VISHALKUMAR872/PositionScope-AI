"""Overview page: research question, status summary, and position-bias concept demo."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Overview — PositionScope AI", page_icon="🔬", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Overview",
    "Long-Context Reliability & Position-Bias Evaluation Workbench",
)

counts = repo.get_dashboard_counts()
runs = repo.list_experiment_runs()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Ingested Documents", counts["documents"])
m2.metric("Benchmark Datasets", counts["datasets"])
m3.metric("Total Experiments", counts["runs"])
m4.metric("Completed Test Cases", counts["results"])

st.markdown("### Core Research Question")
st.info(
    "**How does the position of relevant evidence within a long context affect LLM answer accuracy, "
    "and under which context construction strategies—if any—can this position sensitivity be reduced?**"
)

col_left, col_right = st.columns([3, 2])

with col_left:
    st.markdown("### Supported Research Questions")
    st.markdown(
        """
- **RQ1 (Position Effect):** Does answer accuracy vary when identical evidence moves across 0%, 25%, 50%, 75%, and 100% of the context?
- **RQ2 (Context Length):** How does increasing the number of chunks (e.g., 5 -> 10 -> 20) amplify or alter position sensitivity?
- **RQ3 (Distractors):** How do distractor passages affect evidence utilization?
- **RQ4 (Context Strategies):** Do relevance-first ordering, balanced edge placement, or hierarchical extraction improve reliability over baseline or random ordering?
- **RQ5 (Cross-Model Comparison):** Do different LLMs exhibit different position-sensitivity profiles under identical conditions?
"""
    )

with col_right:
    st.markdown("### Latest Experiment Status")
    if not runs:
        st.warning("No experiments have been run yet. Open **Run Experiments** to launch a smoke test.")
    else:
        latest = runs[0]
        st.write(f"**Run:** `{latest.experiment_name}` (`{latest.run_id}`)")
        st.write(f"**Status:** `{latest.status}` | **Mode:** `{latest.evaluation_mode}`")
        st.write(f"**Provider / Model:** `{latest.provider}` / `{latest.model}`")
        st.write(f"**Progress:** {latest.completed_count}/{latest.total_planned} (errors: {latest.error_count})")

st.markdown("### Conceptual Illustration: Beginning vs. Middle vs. End")
st.caption(
    "Illustrative diagram showing how identical evidence is relocated across fixed distractors "
    "in Controlled / Oracle-Context Evaluation (Mode A)."
)

slot_pos = st.select_slider(
    "Preview evidence placement bin",
    options=[0, 25, 50, 75, 100],
    value=50,
    format_func=lambda x: f"{x}%",
)
n_slots = 5
ev_idx = {0: 0, 25: 1, 50: 2, 75: 3, 100: 4}[slot_pos]
rows = []
for i in range(n_slots):
    rows.append(
        {
            "Slot": i + 1,
            "Role": "GOLD EVIDENCE" if i == ev_idx else f"Distractor #{i + 1}",
            "Relative Position": f"{int((i / (n_slots - 1)) * 100)}%",
        }
    )
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
