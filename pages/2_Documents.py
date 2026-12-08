"""Documents page: upload PDF/DOCX/TXT, configure chunking, inspect chunks, and delete."""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from positionscope.ingestion import ingest_document_bytes
from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Documents — PositionScope AI", page_icon="📄", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Documents & Chunking",
    f"Upload PDF, DOCX, or TXT files (stored locally under `{cfg.uploads_dir.name}/`, limit {cfg.max_upload_mb} MB).",
)

with st.expander("Upload & Ingest Document", expanded=True):
    c1, c2 = st.columns(2)
    chunk_size = c1.number_input("Chunk Size (tokens)", min_value=50, max_value=2000, value=cfg.default_chunk_size, step=50)
    chunk_overlap = c2.number_input("Chunk Overlap (tokens)", min_value=0, max_value=500, value=cfg.default_chunk_overlap, step=25)

    uploaded = st.file_uploader("Choose a PDF, DOCX, or TXT file", type=["pdf", "docx", "txt"])
    if uploaded is not None:
        if st.button("Extract & Chunk Document", type="primary"):
            if chunk_overlap >= chunk_size:
                st.error("Chunk overlap must be strictly smaller than chunk size.")
            else:
                try:
                    with st.spinner("Extracting text and building chunks..."):
                        doc_rec, chunks, _full_text = ingest_document_bytes(
                            uploaded.name,
                            uploaded.getvalue(),
                            uploads_dir=cfg.uploads_dir,
                            chunk_size=int(chunk_size),
                            chunk_overlap=int(chunk_overlap),
                            max_upload_mb=cfg.max_upload_mb,
                        )
                        repo.save_document(doc_rec, chunks)
                    st.success(
                        f"Ingested `{doc_rec.filename}` ({doc_rec.chunk_count} chunks via `{doc_rec.extraction_method}`)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Document ingestion failed: {exc}")

docs = repo.list_documents()
st.markdown("### Ingested Documents")
if not docs:
    st.info("No documents ingested yet. Upload a document above or generate a synthetic dataset.")
else:
    df_docs = pd.DataFrame(
        [
            {
                "document_id": d.document_id,
                "filename": d.filename,
                "type": d.file_type,
                "status": d.status,
                "extraction": d.extraction_method,
                "chunks": d.chunk_count,
                "characters": d.character_count,
                "created_at": d.created_at[:19],
            }
            for d in docs
        ]
    )
    st.dataframe(df_docs, use_container_width=True, hide_index=True)

    selected_doc_id = st.selectbox(
        "Inspect document chunks",
        options=[d.document_id for d in docs],
        format_func=lambda did: next(
            (f"{d.filename} ({d.chunk_count} chunks)" for d in docs if d.document_id == did), did
        ),
    )

    chunks = repo.get_chunks_for_document(selected_doc_id)
    if chunks:
        st.caption(
            f"Showing {len(chunks)} chunks | Tokenization: `{chunks[0].tokenization_method}`"
        )
        preview_df = pd.DataFrame(
            [
                {
                    "chunk_id": c.chunk_id,
                    "page": c.page_number,
                    "tokens": c.token_count,
                    "chars": c.character_count,
                    "preview": c.text[:160] + ("..." if len(c.text) > 160 else ""),
                }
                for c in chunks
            ]
        )
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

        inspect_cid = st.selectbox("View full chunk text", options=[c.chunk_id for c in chunks])
        chosen = next(c for c in chunks if c.chunk_id == inspect_cid)
        st.text_area("Chunk Text", value=chosen.text, height=180, disabled=True)

    with st.expander("Delete Selected Document"):
        confirm_del = st.checkbox(
            f"I confirm deleting `{selected_doc_id}` and all of its chunks.",
            key=f"del_{selected_doc_id}",
        )
        if st.button("Delete Document", disabled=not confirm_del):
            doc_obj = repo.get_document(selected_doc_id)
            if doc_obj and doc_obj.stored_path:
                p = Path(doc_obj.stored_path)
                if p.exists():
                    p.unlink()
            repo.delete_document(selected_doc_id)
            st.success(f"Deleted document `{selected_doc_id}`.")
            st.rerun()
