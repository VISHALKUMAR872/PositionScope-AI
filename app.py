"""PositionScope AI — Streamlit entry point."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from positionscope.ui_helpers import get_app_state

st.set_page_config(
    page_title="PositionScope AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg, repo = get_app_state()
counts = repo.get_dashboard_counts()

st.title("PositionScope AI")
st.subheader("Long-Context Reliability & Position-Bias Evaluation Workbench")

st.markdown(
    """
PositionScope AI is a reproducible research workbench for measuring how the location of
relevant evidence inside a long prompt affects Large Language Model (LLM) accuracy,
inspired by **Liu et al. (2024), *Lost in the Middle: How Language Models Use Long Contexts* (TACL)**.
"""
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", counts["documents"])
c2.metric("Chunks", counts["chunks"])
c3.metric("Datasets", counts["datasets"])
c4.metric("Experiment Runs", counts["runs"])

st.info(
    "Use the sidebar to navigate between **Overview**, **Documents**, **Datasets**, "
    "**Run Experiments**, **Results**, **Compare**, and **Settings**."
)

st.markdown(
    """
### Quick Start
1. Open **Datasets** to inspect the preloaded `synthetic_v1` benchmark or import your own JSONL/CSV cases.
2. Open **Run Experiments** to run a fast offline **Smoke Test** with the deterministic `mock` provider or connect **Ollama** / an **OpenAI-compatible** endpoint.
3. Open **Results** and **Compare** to inspect position-wise accuracy curves, edge-to-middle bias gaps, and export CSV/JSON bundles.
"""
)
