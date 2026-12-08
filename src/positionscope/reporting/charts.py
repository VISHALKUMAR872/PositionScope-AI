"""Plotly visualization builders for position-bias and comparison dashboards."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pandas as pd

from positionscope.evaluation import (
    assign_position_bin,
    compute_error_analysis_by_category,
    summarize_failure_breakdown,
)
from positionscope.schemas import TestCaseResult


def build_position_dataframe(results: Sequence[TestCaseResult]) -> pd.DataFrame:
    """Prepare a clean DataFrame of completed results with actual position bins."""
    rows: List[Dict[str, Any]] = []
    for r in results:
        if r.status != "completed":
            continue
        actual_bin = assign_position_bin(r.actual_position) if r.actual_position is not None else r.requested_position
        rows.append(
            {
                "run_id": r.run_id,
                "model": r.model,
                "strategy": r.strategy,
                "pipeline_type": r.pipeline_type,
                "context_length_chunks": r.context_length_chunks,
                "requested_position": r.requested_position,
                "actual_position_pct": round(r.actual_position * 100.0, 2) if r.actual_position is not None else None,
                "position_bin": actual_bin,
                "answer_exact_match": r.answer_exact_match,
                "answer_f1": r.answer_f1,
                "latency_ms": r.latency_ms,
                "total_tokens": r.total_tokens or 0,
            }
        )
    return pd.DataFrame(rows)


def make_position_metric_chart(
    results: Sequence[TestCaseResult],
    *,
    metric: str = "answer_exact_match",
    color_by: str = "strategy",
    title: str = "Accuracy by Evidence Position",
) -> Any:
    """Build a Plotly line chart of mean EM or F1 across actual position bins."""
    import plotly.express as px

    df = build_position_dataframe(results)
    if df.empty or df["position_bin"].dropna().empty:
        return None

    agg = (
        df.dropna(subset=["position_bin"])
        .groupby(["position_bin", color_by], as_index=False)
        .agg(mean_score=(metric, "mean"), count=(metric, "count"))
        .sort_values("position_bin")
    )
    y_label = "Exact Match" if metric == "answer_exact_match" else "Token F1"
    fig = px.line(
        agg,
        x="position_bin",
        y="mean_score",
        color=color_by,
        markers=True,
        hover_data=["count"],
        title=title,
        labels={"position_bin": "Actual Evidence Position Bin (%)", "mean_score": y_label},
    )
    fig.update_layout(
        template="plotly_white",
        yaxis=dict(range=[-0.05, 1.05]),
        xaxis=dict(tickvals=[0, 25, 50, 75, 100]),
        legend_title_text=color_by.replace("_", " ").title(),
    )
    return fig


def make_context_length_chart(
    results: Sequence[TestCaseResult],
    *,
    metric: str = "answer_exact_match",
    color_by: str = "strategy",
) -> Any:
    """Build a Plotly bar chart of accuracy by context length."""
    import plotly.express as px

    df = build_position_dataframe(results)
    if df.empty:
        return None

    agg = (
        df.groupby(["context_length_chunks", color_by], as_index=False)
        .agg(mean_score=(metric, "mean"), count=(metric, "count"))
        .sort_values("context_length_chunks")
    )
    agg["context_length_label"] = agg["context_length_chunks"].astype(str) + " chunks"
    y_label = "Exact Match" if metric == "answer_exact_match" else "Token F1"
    fig = px.bar(
        agg,
        x="context_length_label",
        y="mean_score",
        color=color_by,
        barmode="group",
        hover_data=["count"],
        title=f"{y_label} by Context Length",
        labels={"context_length_label": "Context Length", "mean_score": y_label},
    )
    fig.update_layout(template="plotly_white", yaxis=dict(range=[0.0, 1.05]))
    return fig


def make_failure_breakdown_chart(results: Sequence[TestCaseResult]) -> Any:
    """Build a Plotly bar chart separating retrieval failures from generation failures."""
    import plotly.express as px

    counts = summarize_failure_breakdown(results)
    if not counts:
        return None
    df = pd.DataFrame(
        [{"category": k.replace("_", " ").title(), "count": v} for k, v in counts.items()]
    )
    fig = px.bar(
        df,
        x="category",
        y="count",
        color="category",
        title="Outcome & Failure Breakdown",
        labels={"category": "Outcome Category", "count": "Test Cases"},
    )
    fig.update_layout(template="plotly_white", showlegend=False)
    return fig


def make_position_x_length_chart(
    results: Sequence[TestCaseResult],
    *,
    metric: str = "answer_exact_match",
    strategy: str | None = "baseline_order",
    title: str = "Position x Context-Length Interaction",
) -> Any:
    """Plot accuracy across position bins with one curve per context length (e.g., 5, 10, 20, 40 chunks)."""
    import plotly.express as px

    scoped = [
        r for r in results
        if r.status == "completed" and (strategy is None or r.strategy == strategy)
    ]
    if not scoped and strategy is not None:
        scoped = [r for r in results if r.status == "completed" and r.strategy != "balanced_edge"]
    df = build_position_dataframe(scoped)
    if df.empty or df["position_bin"].dropna().empty:
        return None

    agg = (
        df.dropna(subset=["position_bin"])
        .groupby(["position_bin", "context_length_chunks"], as_index=False)
        .agg(mean_score=(metric, "mean"), count=(metric, "count"))
        .sort_values(["context_length_chunks", "position_bin"])
    )
    agg["context_length"] = agg["context_length_chunks"].astype(str) + " chunks"
    y_label = "Exact Match" if metric == "answer_exact_match" else "Token F1"
    fig = px.line(
        agg,
        x="position_bin",
        y="mean_score",
        color="context_length",
        markers=True,
        hover_data=["count"],
        title=title,
        labels={"position_bin": "Actual Evidence Position Bin (%)", "mean_score": y_label, "context_length": "Context Length"},
    )
    fig.update_layout(
        template="plotly_white",
        yaxis=dict(range=[-0.05, 1.05]),
        xaxis=dict(tickvals=[0, 25, 50, 75, 100]),
    )
    return fig


def make_category_error_chart(results: Sequence[TestCaseResult]) -> Any:
    """Build a Plotly grouped bar chart of Exact Match and Token F1 by question category."""
    import plotly.express as px

    rows = compute_error_analysis_by_category(results)
    if not rows:
        return None
    chart_rows = []
    for r in rows:
        label = r["question_category"].replace("_", " ").title()
        chart_rows.append({"category": label, "metric": "Exact Match", "score": r["mean_em"] or 0.0, "n": r["completed_records"]})
        chart_rows.append({"category": label, "metric": "Token F1", "score": r["mean_f1"] or 0.0, "n": r["completed_records"]})
    df = pd.DataFrame(chart_rows)
    fig = px.bar(
        df,
        x="category",
        y="score",
        color="metric",
        barmode="group",
        hover_data=["n"],
        title="Accuracy by Question Category",
        labels={"category": "Question Category", "score": "Score"},
    )
    fig.update_layout(template="plotly_white", yaxis=dict(range=[0.0, 1.05]))
    return fig
