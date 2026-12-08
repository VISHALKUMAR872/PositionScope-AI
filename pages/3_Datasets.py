"""Datasets page: built-in synthetic generator, manual QA builder, JSONL/CSV import, and validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import streamlit as st

from positionscope.datasets import (
    generate_multi_evidence_benchmark,
    generate_synthetic_benchmark,
    import_csv,
    import_jsonl,
    validate_dataset,
)
from positionscope.schemas import BenchmarkCase, DatasetRecord
from positionscope.ui_helpers import get_app_state, render_page_header

st.set_page_config(page_title="Datasets — PositionScope AI", page_icon="📚", layout="wide")
cfg, repo = get_app_state()
render_page_header(
    "Benchmark Datasets",
    "Manage built-in synthetic benchmarks, build custom QA cases from uploaded documents, import JSONL/CSV, and verify readiness.",
)

tab_manage, tab_manual, tab_synth, tab_import = st.tabs(
    ["Inspect & Validate", "Manual QA Builder", "Generate Synthetic Benchmark", "Import JSONL / CSV"]
)

with tab_manage:
    datasets = repo.list_datasets()
    if not datasets:
        st.info("No datasets available. Generate a synthetic benchmark, build cases manually, or import a file.")
    else:
        ds_id = st.selectbox(
            "Select Dataset",
            options=[d.dataset_id for d in datasets],
            format_func=lambda did: next(
                (f"{d.name} ({d.case_count} cases, {d.chunk_count} chunks)" for d in datasets if d.dataset_id == did),
                did,
            ),
        )
        cases = repo.get_cases_for_dataset(ds_id)
        chunks = repo.get_chunks_for_dataset(ds_id)
        report = validate_dataset(ds_id, cases, chunks, requested_context_lengths=[5, 10, 20])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cases", report.total_cases)
        c2.metric("Valid Cases", report.valid_cases)
        c3.metric("Corpus Chunks", report.total_chunks)
        c4.metric("Max Context Length", f"{report.max_supported_context_length} chunks")

        if report.is_valid:
            st.success("Dataset Readiness: Valid and ready for controlled & RAG experiments.")
        else:
            st.error(f"Dataset has {len(report.errors)} validation error(s).")
            for err in report.errors[:15]:
                st.write(f"- **[{err.code}]** {err.message}")
        if report.warnings:
            with st.expander(f"Warnings ({len(report.warnings)})"):
                for warn in report.warnings[:15]:
                    st.write(f"- {warn.message}")

        st.markdown("#### Benchmark Cases Preview")
        st.caption("Gold answers are shown here for dataset administration only and are never sent to the LLM.")
        if cases:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "case_id": c.case_id,
                            "domain": c.domain,
                            "difficulty": c.difficulty,
                            "question": c.question,
                            "gold_answer": c.gold_answer,
                            "evidence_ids": ", ".join(c.evidence_ids),
                            "distractors": len(c.distractor_ids),
                        }
                        for c in cases
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

with tab_manual:
    st.markdown("#### Create a QA Case Manually from Ingested Document Chunks")
    all_docs = repo.list_documents()
    if not all_docs:
        st.warning("No ingested documents found. Upload a PDF, DOCX, or TXT file on the **Documents** page first.")
    else:
        existing_datasets = repo.list_datasets()
        target_mode = st.radio(
            "Target Dataset",
            options=["Create New Custom Dataset", "Append to Existing Dataset"],
            horizontal=True,
        )

        if target_mode == "Create New Custom Dataset":
            mc1, mc2 = st.columns(2)
            manual_ds_id = mc1.text_input("New Dataset ID", value="my_custom_qa_v1")
            manual_ds_name = mc2.text_input("Dataset Display Name", value="My Custom Document QA")
            manual_doc_ids = st.multiselect(
                "Corpus Documents (chunks available as evidence & distractors)",
                options=[d.document_id for d in all_docs],
                default=[all_docs[0].document_id],
                format_func=lambda did: next((f"{d.filename} ({d.chunk_count} chunks)" for d in all_docs if d.document_id == did), did),
                key="manual_new_docs",
            )
            available_chunks = []
            for did in manual_doc_ids:
                available_chunks.extend(repo.get_chunks_for_document(did))
            existing_cases = []
        else:
            if not existing_datasets:
                st.info("No existing datasets yet — switch to 'Create New Custom Dataset'.")
                available_chunks = []
                manual_ds_id = ""
                manual_ds_name = ""
                existing_cases = []
            else:
                manual_ds_id = st.selectbox(
                    "Existing Dataset",
                    options=[d.dataset_id for d in existing_datasets],
                    format_func=lambda did: next((f"{d.name} ({d.case_count} cases)" for d in existing_datasets if d.dataset_id == did), did),
                    key="manual_existing_ds",
                )
                ds_obj = repo.get_dataset(manual_ds_id)
                manual_ds_name = ds_obj.name if ds_obj else manual_ds_id
                available_chunks = repo.get_chunks_for_dataset(manual_ds_id)
                existing_cases = repo.get_cases_for_dataset(manual_ds_id)

        if available_chunks:
            chunk_by_id = {c.chunk_id: c for c in available_chunks}
            selected_ev_ids = st.multiselect(
                "Select Gold Evidence Chunk(s)",
                options=[c.chunk_id for c in available_chunks],
                format_func=lambda cid: f"{cid} — {chunk_by_id[cid].text[:90]}...",
            )
            if selected_ev_ids:
                st.caption("Selected Evidence Text (verify that your gold answer is explicitly supported):")
                for cid in selected_ev_ids:
                    st.info(f"**{cid}**: {chunk_by_id[cid].text}")

            next_num = len(existing_cases) + 1
            with st.form("manual_qa_form"):
                f1, f2, f3 = st.columns(3)
                case_id = f1.text_input("Case ID", value=f"manual_{next_num:04d}")
                domain = f2.text_input("Domain", value="custom")
                difficulty = f3.selectbox("Difficulty", options=["easy", "medium", "hard"], index=1)
                question = st.text_area("Question", height=80, placeholder="Enter an unambiguous question supported by the selected chunk(s)...")
                g1, g2 = st.columns(2)
                gold_answer = g1.text_input("Gold Answer (short exact span)", placeholder="e.g., 75% or 14 days")
                aliases_raw = g2.text_input("Answer Aliases (optional, separate with |)", placeholder="e.g., 75 percent | seventy-five percent")
                verify_supported = st.checkbox("I verified that the selected evidence chunk(s) explicitly support this gold answer.")

                if st.form_submit_button("Save QA Case to Dataset", type="primary"):
                    clean_ds_id = manual_ds_id.strip().replace(" ", "_")
                    clean_cid = case_id.strip()
                    if not clean_ds_id:
                        st.error("Please provide a valid Dataset ID.")
                    elif not selected_ev_ids:
                        st.error("Select at least one gold evidence chunk above.")
                    elif not question.strip() or not gold_answer.strip() or not clean_cid:
                        st.error("Case ID, Question, and Gold Answer are required.")
                    elif not verify_supported:
                        st.error("Please confirm that the selected evidence supports the gold answer.")
                    elif any(c.case_id == clean_cid for c in existing_cases):
                        st.error(f"Case ID '{clean_cid}' already exists in '{clean_ds_id}'.")
                    else:
                        aliases = [a.strip() for a in aliases_raw.split("|") if a.strip()]
                        new_case = BenchmarkCase(
                            case_id=clean_cid,
                            dataset_id=clean_ds_id,
                            question=question.strip(),
                            gold_answer=gold_answer.strip(),
                            answer_aliases=aliases,
                            evidence_ids=list(selected_ev_ids),
                            distractor_ids=[],
                            domain=domain.strip() or "custom",
                            difficulty=difficulty,
                            metadata={"created_manually": True},
                        )
                        updated_cases = existing_cases + [new_case]
                        val = validate_dataset(clean_ds_id, updated_cases, available_chunks)
                        if not val.is_valid:
                            st.error("Validation failed: " + "; ".join(e.message for e in val.errors))
                        else:
                            ds_rec = DatasetRecord(
                                dataset_id=clean_ds_id,
                                name=manual_ds_name.strip() or clean_ds_id,
                                description="Custom dataset created via Manual QA Builder",
                                source_type="custom",
                                case_count=len(updated_cases),
                                chunk_count=len(available_chunks),
                            )
                            repo.save_dataset(ds_rec, updated_cases, [c.chunk_id for c in available_chunks])
                            st.success(f"Saved case `{clean_cid}` to dataset `{clean_ds_id}` ({len(updated_cases)} total cases).")
                            st.rerun()
        else:
            st.info("Select at least one document with chunks to create a manual QA case.")

with tab_synth:
    st.markdown("#### Generate a New Deterministic Synthetic Benchmark")
    s1, s2, s3 = st.columns(3)
    new_ds_id = s1.text_input("Dataset ID", value="synthetic_custom")
    num_cases = s2.slider("Number of Cases", min_value=5, max_value=30, value=20)
    seed = s3.number_input("Random Seed", min_value=0, max_value=999999, value=42)
    if st.button("Generate Synthetic Dataset", type="primary"):
        clean_id = new_ds_id.strip().replace(" ", "_")
        if not clean_id:
            st.error("Please enter a valid Dataset ID.")
        else:
            doc, chunks, ds, cases = generate_synthetic_benchmark(
                dataset_id=clean_id,
                name=f"Synthetic Benchmark ({clean_id}, seed={seed})",
                num_cases=int(num_cases),
                seed=int(seed),
            )
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])
            st.success(f"Created `{clean_id}` with {len(cases)} cases and {len(chunks)} chunks.")
            st.rerun()
    st.divider()
    st.markdown("#### Generate Built-in Multi-Evidence Benchmark (2 Evidence Chunks per Case)")
    st.caption("Designed to evaluate dual-edge placement (`balanced_edge`) where two separate passages must be synthesized.")
    ms1, ms2 = st.columns(2)
    multi_ds_id = ms1.text_input("Multi-Evidence Dataset ID", value="synthetic_multi_v1")
    multi_seed = ms2.number_input("Multi-Evidence Seed", min_value=0, max_value=999999, value=42)
    if st.button("Generate Multi-Evidence Benchmark"):
        clean_mid = multi_ds_id.strip().replace(" ", "_")
        if clean_mid:
            doc, chunks, ds, cases = generate_multi_evidence_benchmark(
                dataset_id=clean_mid,
                name=f"Multi-Evidence Benchmark ({clean_mid}, seed={multi_seed})",
                seed=int(multi_seed),
            )
            repo.save_document(doc, chunks)
            repo.save_dataset(ds, cases, [c.chunk_id for c in chunks])
            st.success(f"Created `{clean_mid}` with {len(cases)} 2-evidence cases and {len(chunks)} chunks.")
            st.rerun()


with tab_import:
    st.markdown("#### Import Custom JSONL or CSV Benchmark")
    template_jsonl = json.dumps(
        {
            "case_id": "case_0001",
            "question": "What is the minimum attendance requirement?",
            "gold_answer": "75%",
            "answer_aliases": ["seventy-five percent", "75 percent"],
            "evidence_ids": ["synthetic_v1_chunk_0000"],
            "distractor_ids": [],
            "domain": "university_policy",
            "difficulty": "easy",
        }
    )
    st.download_button(
        "Download JSONL Template",
        data=template_jsonl + "\n",
        file_name="benchmark_template.jsonl",
        mime="application/jsonl",
    )

    imp_ds_id = st.text_input("Target Dataset ID", value="custom_import_v1")
    imp_name = st.text_input("Dataset Display Name", value="Custom Imported Benchmark")
    all_docs = repo.list_documents()
    selected_doc_ids = st.multiselect(
        "Associate Corpus Documents (chunks referenced by evidence_ids)",
        options=[d.document_id for d in all_docs],
        default=[d.document_id for d in all_docs[:1]],
        format_func=lambda did: next((d.filename for d in all_docs if d.document_id == did), did),
    )
    up_file = st.file_uploader("Upload JSONL or CSV file", type=["jsonl", "csv"])
    if up_file is not None and st.button("Validate & Import Dataset", type="primary"):
        text = up_file.getvalue().decode("utf-8", errors="replace")
        imp_res = (
            import_jsonl(text, dataset_id=imp_ds_id.strip())
            if up_file.name.lower().endswith(".jsonl")
            else import_csv(text, dataset_id=imp_ds_id.strip())
        )
        if imp_res.has_errors:
            st.error(f"Found {len(imp_res.errors)} row-level import error(s). Invalid rows were NOT discarded.")
            for err in imp_res.errors:
                st.write(f"- **Row {err.row_number}** [{err.code}]: {err.message}")
        else:
            corpus_chunks = []
            for did in selected_doc_ids:
                corpus_chunks.extend(repo.get_chunks_for_document(did))
            val = validate_dataset(imp_ds_id.strip(), imp_res.cases, corpus_chunks)
            if not val.is_valid:
                st.error(f"Corpus validation failed with {len(val.errors)} error(s):")
                for err in val.errors[:15]:
                    st.write(f"- [{err.code}] {err.message}")
            else:
                ds_rec = DatasetRecord(
                    dataset_id=imp_ds_id.strip(),
                    name=imp_name.strip() or imp_ds_id.strip(),
                    description=f"Imported from {up_file.name}",
                    source_type="imported",
                    case_count=len(imp_res.cases),
                    chunk_count=len(corpus_chunks),
                )
                repo.save_dataset(ds_rec, imp_res.cases, [c.chunk_id for c in corpus_chunks])
                st.success(f"Imported `{ds_rec.dataset_id}` ({len(imp_res.cases)} validated cases).")
                st.rerun()
