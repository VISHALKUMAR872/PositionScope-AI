"""Academic PDF experiment report generator using fpdf2."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from positionscope.evaluation import (
    clustered_bootstrap_mean_ci,
    compute_error_analysis_by_category,
    compute_grouped_summaries,
    compute_operational_metrics,
    compute_position_bias_summary,
    compute_position_x_length_interaction,
    summarize_failure_breakdown,
)
from positionscope.schemas import ExperimentRunRecord, TestCaseResult


def _safe_ascii(text: str) -> str:
    """Ensure built-in Helvetica PDF font renders cleanly without Unicode encoding errors."""
    return (
        str(text)
        .replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


def _fmt_num(val: Optional[float], digits: int = 3, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def generate_pdf_report_bytes(
    run: ExperimentRunRecord,
    results: Sequence[TestCaseResult],
    *,
    pricing_per_million: Optional[Dict[str, Dict[str, float]]] = None,
) -> bytes:
    """Generate a structured, reproducible PDF experiment summary report."""
    ops = compute_operational_metrics(results, pricing_per_million=pricing_per_million)
    pos = compute_position_bias_summary(results)
    grouped = compute_grouped_summaries(results)
    failures = summarize_failure_breakdown(results)
    categories = compute_error_analysis_by_category(results)
    interaction = compute_position_x_length_interaction(results)

    completed = [r for r in results if r.status == "completed"]
    n_unique_cases = len({r.case_id for r in completed})
    em_ci = clustered_bootstrap_mean_ci(results, metric="answer_exact_match")
    f1_ci = clustered_bootstrap_mean_ci(results, metric="answer_f1")

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(29, 78, 216)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(
        pdf.epw,
        12,
        _safe_ascii("PositionScope AI -- Experiment Report"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.set_text_color(15, 23, 42)
    pdf.ln(3)

    if run.provider == "mock":
        pdf.set_fill_color(254, 243, 199)
        pdf.set_text_color(146, 64, 14)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            5.5,
            _safe_ascii(
                "NOTICE: This run used MockLLMProvider. Output is strictly synthetic for pipeline "
                "verification and must NOT be cited as real LLM empirical performance."
            ),
            fill=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_text_color(15, 23, 42)
        pdf.ln(3)

    # 1. Run Metadata
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "1. Experiment Metadata", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    meta_lines = [
        f"Experiment Name: {run.experiment_name}  |  Run ID: {run.run_id}",
        f"Dataset: {run.dataset_id}  |  Evaluation Mode: {run.evaluation_mode}",
        f"Provider / Model: {run.provider} / {run.model}"
        + (f"  |  Digest: {str(run.model_digest)[:16]}" if run.model_digest else "")
        + f"  |  Status: {run.status}",
        f"Prompt Version: {run.prompt_version} (hash: {run.prompt_hash})  |  Created: {run.created_at[:19]} UTC",
        f"Records: {ops['completed_records']} completed / {ops['total_records']} total  |  Error Rate: {ops['error_rate']*100:.1f}%",
    ]
    for line in meta_lines:
        pdf.cell(pdf.epw, 5.5, _safe_ascii(line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(3)

    # 2. Executive Metrics + 95% Bootstrap CIs
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "2. Overall Performance & Position-Bias Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    em_ci_str = f"[{em_ci[0]:.3f}, {em_ci[1]:.3f}] (n_cases={n_unique_cases})" if em_ci else f"Suppressed (n_cases={n_unique_cases} < 10)"
    f1_ci_str = f"[{f1_ci[0]:.3f}, {f1_ci[1]:.3f}] (n_cases={n_unique_cases})" if f1_ci else f"Suppressed (n_cases={n_unique_cases} < 10)"
    kpi_rows = [
        ("Mean EM (95% Case-Clustered CI)", f"{_fmt_num(ops['mean_em'])}  (CI: {em_ci_str})"),
        ("Mean F1 (95% Case-Clustered CI)", f"{_fmt_num(ops['mean_f1'])}  (CI: {f1_ci_str})"),
        (
            "Edge-to-Middle Gap (EM / F1)",
            f"{_fmt_num(pos['edge_to_middle_gap_em'], signed=True)} / {_fmt_num(pos['edge_to_middle_gap_f1'], signed=True)}",
        ),
        ("Position Range (EM / F1)", f"{_fmt_num(pos['position_range_em'])} / {_fmt_num(pos['position_range_f1'])}"),
        ("Latency (Mean / Median)", f"{_fmt_num(ops['mean_latency_ms'], 1)} ms / {_fmt_num(ops['median_latency_ms'], 1)} ms"),
        (
            "Response vs Answer Validity",
            f"Strict JSON: {ops['strict_json_rate']*100:.1f}%  |  Recovered: {ops['truncated_recovered_rate']*100:.1f}%  |  Parse Err: {ops['parse_error_rate']*100:.1f}%",
        ),
        ("Total Tokens / Model Calls", f"{ops['total_tokens']:,} tokens across {ops['total_model_calls']} calls"),
    ]
    for label, val in kpi_rows:
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(75, 6, _safe_ascii(label), border=1)
        pdf.set_font("Helvetica", "", 9)
        pdf.cell(pdf.epw - 75, 6, _safe_ascii(val), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    # 3. Position-Bin Accuracy Breakdown
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "3. Accuracy by Actual Evidence Position Bin", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    if pos.get("excluded_strategies"):
        pdf.set_font("Helvetica", "I", 8.5)
        excl = ", ".join(pos["excluded_strategies"])
        pdf.cell(
            pdf.epw,
            5,
            _safe_ascii(f"Note: Dual-edge strategy ({excl}) excluded from pooled position bins to avoid midpoint contamination."),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    headers = ["Bin (%)", "N", "Mean Actual Pos", "Exact Match", "Token F1"]
    widths = [28, 22, 42, 44, 44]
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", "B", 9)
    for h, w in zip(headers, widths):
        pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for b in (0, 25, 50, 75, 100):
        vals = [
            f"{b}%",
            str(pos["counts_by_bin"].get(b, 0)),
            _fmt_num(pos["mean_actual_position_by_bin"].get(b), 3),
            _fmt_num(pos["em_by_bin"].get(b), 3),
            _fmt_num(pos["f1_by_bin"].get(b), 3),
        ]
        for v, w in zip(vals, widths):
            pdf.cell(w, 6, v, border=1, align="C")
        pdf.ln()
    pdf.ln(4)

    # 4. Grouped Strategy & Pipeline Table
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "4. Strategy & Context-Length Comparison", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    g_headers = ["Strategy", "Pipeline", "Chunks", "N", "EM", "F1", "Gap (EM)", "Tokens"]
    g_widths = [42, 24, 16, 12, 18, 18, 24, 26]
    pdf.set_font("Helvetica", "B", 8.5)
    for h, w in zip(g_headers, g_widths):
        pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 8.5)
    for g in grouped:
        row_vals = [
            str(g["strategy"])[:22],
            str(g["pipeline_type"])[:12],
            str(g["context_length_chunks"]),
            str(g["n_observations"]),
            _fmt_num(g["mean_em"], 3),
            _fmt_num(g["mean_f1"], 3),
            _fmt_num(g["edge_to_middle_gap_em"], 3, signed=True),
            f"{g['total_tokens']:,}",
        ]
        for v, w in zip(row_vals, g_widths):
            pdf.cell(w, 6, _safe_ascii(v), border=1, align="C")
        pdf.ln()
    pdf.ln(4)

    # 4b. Position x Context-Length Interaction (when >= 2 context lengths evaluated)
    if len(interaction["by_context_length"]) >= 2:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "4b. Position x Context-Length Interaction", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        i_headers = ["Chunks", "N", "Mean EM", "0% EM", "50% EM", "100% EM", "Gap (EM)", "End Decay"]
        i_widths = [20, 16, 22, 22, 22, 24, 27, 27]
        pdf.set_fill_color(241, 245, 249)
        pdf.set_font("Helvetica", "B", 8.5)
        for h, w in zip(i_headers, i_widths):
            pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8.5)
        for row in interaction["by_context_length"]:
            bins = row["em_by_bin"]
            vals = [
                str(row["context_length_chunks"]),
                str(row["n_observations"]),
                _fmt_num(row["mean_em"], 3),
                _fmt_num(bins.get(0), 3),
                _fmt_num(bins.get(50), 3),
                _fmt_num(bins.get(100), 3),
                _fmt_num(row["edge_to_middle_gap_em"], 3, signed=True),
                _fmt_num(row["end_decay_em"], 3, signed=True),
            ]
            for v, w in zip(vals, i_widths):
                pdf.cell(w, 6, _safe_ascii(v), border=1, align="C")
            pdf.ln()
        slope_str = (
            f"Slope per +10 chunks -- Gap: {_fmt_num(interaction['gap_slope_per_10_chunks'], 3, signed=True)}  |  "
            f"End Decay: {_fmt_num(interaction['end_decay_slope_per_10_chunks'], 3, signed=True)}  |  "
            f"Mean EM: {_fmt_num(interaction['mean_em_slope_per_10_chunks'], 3, signed=True)}"
        )
        pdf.set_font("Helvetica", "I", 8.5)
        pdf.cell(pdf.epw, 5.5, _safe_ascii(slope_str), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

    # 4c. Error Analysis by Question Category
    if categories:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(pdf.epw, 8, "4c. Accuracy & Errors by Question Category", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        c_headers = ["Category", "N", "Mean EM", "Mean F1", "Parse Err %", "Recovered %"]
        c_widths = [48, 18, 28, 28, 29, 29]
        pdf.set_fill_color(241, 245, 249)
        pdf.set_font("Helvetica", "B", 8.5)
        for h, w in zip(c_headers, c_widths):
            pdf.cell(w, 6.5, h, border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8.5)
        for c in categories:
            vals = [
                c["question_category"].replace("_", " ").title()[:24],
                str(c["completed_records"]),
                _fmt_num(c["mean_em"], 3),
                _fmt_num(c["mean_f1"], 3),
                f"{c['parse_error_rate']*100:.1f}%",
                f"{c['truncated_recovered_rate']*100:.1f}%",
            ]
            for v, w in zip(vals, c_widths):
                pdf.cell(w, 6, _safe_ascii(v), border=1, align="C")
            pdf.ln()
        pdf.ln(3)

    # 5. Outcome / Failure Breakdown
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "5. Outcome & Failure Breakdown", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    for cat, cnt in sorted(failures.items()):
        pdf.cell(
            pdf.epw,
            5.5,
            _safe_ascii(f"- {cat.replace('_', ' ').title()}: {cnt}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
    pdf.ln(3)

    # 6. Methodological Limitations (Section 19.4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(pdf.epw, 8, "6. Methodological Disclosures & Limitations", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8.5)
    limitations = [
        "1. Synthetic benchmarks are controlled diagnostics and may not generalize directly to natural documents.",
        "2. Token positions are measured over document context using the recorded tokenizer/fallback method.",
        "3. Oracle relevance-first ordering uses gold annotations for diagnostic upper bounds, not deployable retrieval.",
        "4. Hierarchical processing changes intermediate representation and uses extra calls; compare separately.",
        "5. Small-sample differences should be verified with paired statistical tests before claiming significance.",
    ]
    for lim in limitations:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.8, _safe_ascii(lim), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    raw = pdf.output()
    return bytes(raw)
