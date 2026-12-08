"""Shared Streamlit session helpers keeping UI code decoupled from business logic."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import streamlit as st

from positionscope.config import AppConfig
from positionscope.datasets import generate_synthetic_benchmark
from positionscope.persistence import Database, Repository


def ensure_src_on_path() -> None:
    src_dir = str(Path(__file__).resolve().parents[1])
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def get_app_state() -> Tuple[AppConfig, Repository]:
    """Initialize and cache AppConfig and SQLite Repository in Streamlit session state."""
    if "ps_config" not in st.session_state:
        st.session_state["ps_config"] = AppConfig.from_env()

    cfg: AppConfig = st.session_state["ps_config"]
    db = Database(cfg.db_path)
    repo = Repository(db)

    # Auto-seed the built-in synthetic benchmark once so the app is immediately usable
    if not st.session_state.get("ps_seeded_builtin"):
        if repo.get_dataset("synthetic_v1") is None:
            doc, chunks, dataset, cases = generate_synthetic_benchmark(
                dataset_id="synthetic_v1", num_cases=30, seed=42
            )
            repo.save_document(doc, chunks)
            repo.save_dataset(dataset, cases, [c.chunk_id for c in chunks])
        st.session_state["ps_seeded_builtin"] = True

    return cfg, repo


def render_page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)
    st.divider()
