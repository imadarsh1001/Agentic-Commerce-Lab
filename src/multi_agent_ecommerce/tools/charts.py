"""Structured chart generation from cached SQL results (no code exec).

The viz agent specifies a chart declaratively (type + columns); the tool
renders it with matplotlib (Agg) and saves a PNG under outputs/charts/.
"""

from __future__ import annotations

import logging
import uuid

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import; headless-safe

import pandas as pd
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from multi_agent_ecommerce import config
from multi_agent_ecommerce.tools.sql_exec import RESULT_STORE

logger = logging.getLogger(__name__)

MAX_PIE_SLICES = 12
MAX_ROWS = 50


def _save(fig, chart_type: str) -> str:
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CHARTS_DIR / f"chart_{chart_type}_{uuid.uuid4().hex[:8]}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return str(path)


def _render(df: pd.DataFrame, chart_type: str, x: str, y: str, title: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    values = pd.to_numeric(df[y], errors="coerce")
    if values.isna().any():
        raise ValueError(f"column '{y}' is not fully numeric; aggregate it in SQL first")

    if chart_type == "bar":
        plot_df = pd.DataFrame({"x": df[x].astype(str), "y": values}).sort_values(
            "y", ascending=False
        )
        ax.bar(plot_df["x"], plot_df["y"], color="#4C72B0")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        plt.xticks(rotation=30, ha="right")
    elif chart_type == "line":
        ax.plot(df[x].astype(str), values, marker="o", color="#4C72B0")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        plt.xticks(rotation=30, ha="right")
    elif chart_type == "pie":
        plot_df = pd.DataFrame({"x": df[x].astype(str), "y": values})
        if len(plot_df) > MAX_PIE_SLICES:
            top = plot_df.nlargest(MAX_PIE_SLICES - 1, "y")
            other = plot_df.drop(top.index)["y"].sum()
            plot_df = pd.concat([top, pd.DataFrame([{"x": "other", "y": other}])], ignore_index=True)
        ax.pie(plot_df["y"], labels=plot_df["x"], autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
    else:  # pragma: no cover — schema-validated earlier
        raise ValueError(f"unsupported chart_type '{chart_type}'")

    ax.set_title(title or f"{y} by {x}")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


@tool
def create_chart(
    result_id: str,
    chart_type: str,
    x: str,
    y: str,
    title: str = "",
    config: RunnableConfig | None = None,
) -> str:
    """Render a chart from a cached run_sql result and save it as a PNG.

    Args:
        result_id: result_id from a previous run_sql call (same conversation).
        chart_type: one of "bar", "line", "pie".
        x: column name for the categories / time axis.
        y: numeric column name to plot (must be fully numeric — aggregate in SQL).
        title: chart title; defaults to "<y> by <x>".
    """
    thread_id = (config or {}).get("configurable", {}).get("thread_id", "_default")
    df = RESULT_STORE.get(thread_id, result_id)
    if df is None:
        known = "no results cached yet" 
        return (
            f"ERROR: result_id '{result_id}' not found in this conversation "
            f"({known}); run run_sql first and use its result_id."
        )
    if chart_type not in {"bar", "line", "pie"}:
        return "ERROR: chart_type must be one of 'bar', 'line', 'pie'."
    for col in (x, y):
        if col not in df.columns:
            return f"ERROR: column '{col}' not in result columns {list(df.columns)}."
    if len(df) > MAX_ROWS:
        return f"ERROR: result has {len(df)} rows; aggregate it in SQL to <= {MAX_ROWS} rows first."

    try:
        fig = _render(df, chart_type, x, y, title)
    except ValueError as e:
        return f"ERROR: {e}"
    path = _save(fig, chart_type)
    import matplotlib.pyplot as plt

    plt.close(fig)
    logger.info("chart saved: %s", path)
    return (
        f"chart saved: {path}\n"
        f"({chart_type}, {len(df)} source rows, x={x!r}, y={y!r}, title={title!r})"
    )
