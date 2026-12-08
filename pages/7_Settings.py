"""Settings page: provider endpoints, masked API key entry, pricing, and safe data reset."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st

from positionscope.persistence import Database
from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Settings — PositionScope AI", page_icon="⚙️", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Settings & Storage",
    "Configure LLM endpoints, default parameters, optional cost pricing, and local SQLite storage.",
)

st.markdown("### Provider Configuration")
with st.form("provider_settings_form"):
    c1, c2 = st.columns(2)
    ollama_url = c1.text_input("Ollama Base URL", value=cfg.ollama_base_url)
    ollama_model = c1.text_input("Default Ollama Model", value=cfg.ollama_default_model)

    openai_base = c2.text_input("OpenAI-Compatible API Base URL", value=cfg.openai_api_base)
    openai_model = c2.text_input("Default OpenAI-Compatible Model", value=cfg.openai_default_model)
    # Never display existing API key in plain text
    new_api_key = c2.text_input(
        "API Key (kept in memory for this session only; prefer .env for local dev)",
        value="",
        type="password",
        placeholder="Configured via environment" if cfg.openai_api_key else "Enter API key...",
    )

    p1, p2, p3 = st.columns(3)
    default_seed = p1.number_input("Default Seed", min_value=0, max_value=999999, value=cfg.default_seed)
    default_temp = p2.number_input("Default Temperature", min_value=0.0, max_value=1.0, value=cfg.default_temperature, step=0.1)
    default_max_toks = p3.number_input("Default Max Output Tokens", min_value=64, max_value=4096, value=cfg.default_max_tokens, step=64)

    if st.form_submit_button("Save Session Settings", type="primary"):
        cfg.ollama_base_url = ollama_url.strip().rstrip("/")
        cfg.ollama_default_model = ollama_model.strip()
        cfg.openai_api_base = openai_base.strip().rstrip("/")
        cfg.openai_default_model = openai_model.strip()
        if new_api_key.strip():
            cfg.openai_api_key = new_api_key.strip()
        cfg.default_seed = int(default_seed)
        cfg.default_temperature = float(default_temp)
        cfg.default_max_tokens = int(default_max_toks)
        st.success("Updated session settings (API keys are never written to SQLite or logs).")

st.markdown("### Optional Provider Pricing (for Cost Estimates)")
st.caption("Prices are never hard-coded. Enter per-1M-token rates only if you want estimated USD cost in Results.")
with st.form("pricing_form"):
    pr1, pr2, pr3 = st.columns(3)
    price_model = pr1.text_input("Model Name", value=cfg.openai_default_model)
    in_price = pr2.number_input("Input USD / 1M tokens", min_value=0.0, value=0.0, step=0.05)
    out_price = pr3.number_input("Output USD / 1M tokens", min_value=0.0, value=0.0, step=0.05)
    if st.form_submit_button("Set Model Pricing"):
        if price_model.strip():
            cfg.provider_pricing[price_model.strip()] = {"input": float(in_price), "output": float(out_price)}
            st.success(f"Saved session pricing for `{price_model.strip()}`.")

st.markdown("### Local Storage & Data Management")
st.json(cfg.safe_summary())

with st.expander("Danger Zone — Reset Local Database"):
    st.warning("This permanently deletes all ingested documents, custom datasets, and saved experiment runs.")
    confirm_reset = st.checkbox("I understand and want to permanently clear all SQLite data.")
    if st.button("Clear All Local Data", disabled=not confirm_reset):
        Database(cfg.db_path).clear_all_data()
        st.session_state["ps_seeded_builtin"] = False
        st.success("All local database records cleared. Reloading built-in synthetic dataset...")
        st.rerun()
