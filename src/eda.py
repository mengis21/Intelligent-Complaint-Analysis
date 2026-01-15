from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.express as px

from . import config


def compute_summary_stats(df: pd.DataFrame) -> Dict[str, object]:
    stats: Dict[str, object] = {
        "total_complaints": int(len(df)),
        "unique_companies": int(df["company"].nunique()),
        "unique_products": int(df["product"].nunique()),
        "unique_product_categories": int(df.get("product_category", pd.Series(dtype=str)).nunique()),
        "median_narrative_words": int(df.get("narrative_word_count", pd.Series([0])).median()),
        "mean_narrative_words": round(float(df.get("narrative_word_count", pd.Series([0])).mean()), 1),
    }

    if "date_received" in df.columns:
        stats["start_date"] = df["date_received"].min()
        stats["end_date"] = df["date_received"].max()

    top_issues = df["issue"].value_counts().head(5)
    stats["top_issues"] = top_issues.to_dict()

    top_states = df["state"].value_counts().head(5)
    stats["top_states"] = top_states.to_dict()

    return stats


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_top_categories(df: pd.DataFrame, column: str, output_path: Path, top_n: int = 10) -> None:
    counts = df[column].value_counts().head(top_n)
    _ensure_parent(output_path)
    plot_df = counts.reset_index()
    plot_df.columns = [column, "complaints"]

    fig = px.bar(
        plot_df,
        x="complaints",
        y=column,
        orientation="h",
        title=f"Top {top_n} {column.replace('_', ' ').title()} by Volume",
        labels={"complaints": "Complaints", column: column.replace('_', ' ').title()},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    fig.write_image(str(output_path), scale=2)


def plot_narrative_length_distribution(
    df: pd.DataFrame,
    output_path: Path,
    column: str = "narrative_word_count",
    title: Optional[str] = None,
    max_words: int = 1000,
) -> None:
    if column not in df.columns:
        return

    _ensure_parent(output_path)
    values = df[column].clip(lower=0, upper=max_words)
    plot_df = pd.DataFrame({column: values})
    fig = px.histogram(
        plot_df,
        x=column,
        nbins=50,
        title=title or "Narrative Length Distribution (Word Count)",
        labels={column: "Words (clipped)", "count": "Complaints"},
    )
    fig.write_image(str(output_path), scale=2)


def plot_monthly_trend(df: pd.DataFrame, output_path: Path) -> None:
    if "year_month" not in df.columns:
        return
    monthly = df.groupby("year_month").size().reset_index(name="complaints")
    monthly = monthly.sort_values("year_month")
    _ensure_parent(output_path)
    fig = px.line(
        monthly,
        x="year_month",
        y="complaints",
        markers=True,
        title="Monthly Complaint Volume",
        labels={"year_month": "Month", "complaints": "Complaints"},
    )
    fig.update_xaxes(tickangle=45)
    fig.write_image(str(output_path), scale=2)


def write_summary_markdown(stats: Dict[str, object], output_path: Path) -> None:
    _ensure_parent(output_path)
    lines = ["# Task 1 Summary", ""]
    lines.append(f"Total complaints: {stats['total_complaints']:,}")
    lines.append(f"Unique companies: {stats['unique_companies']:,}")
    lines.append(f"Unique products: {stats['unique_products']:,}")
    if "unique_product_categories" in stats:
        lines.append(f"Unique product categories: {stats['unique_product_categories']:,}")

    lines.append(
        f"Average narrative words: {stats['mean_narrative_words']} (median {stats['median_narrative_words']})"
    )
    if "start_date" in stats and "end_date" in stats:
        lines.append(f"Date range: {stats['start_date'].date()} to {stats['end_date'].date()}")
    lines.append("")

    lines.append("## Top Issues")
    for issue, count in stats["top_issues"].items():
        lines.append(f"- {issue}: {count:,}")
    lines.append("")

    lines.append("## Top States")
    for state, count in stats["top_states"].items():
        lines.append(f"- {state}: {count:,}")
    lines.append("")

    output_path.write_text("\n".join(lines))
