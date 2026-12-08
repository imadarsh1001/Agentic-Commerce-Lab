"""Chart tool tests (deterministic: renders + saves, no LLM)."""

import pandas as pd
import pytest

from multi_agent_ecommerce import config
from multi_agent_ecommerce.tools.charts import create_chart
from multi_agent_ecommerce.tools.sql_exec import RESULT_STORE


@pytest.fixture()
def chart_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHARTS_DIR", tmp_path)
    return tmp_path


@pytest.fixture()
def cached_result():
    df = pd.DataFrame(
        {
            "category": ["bed_bath_table", "health_beauty", "sports_leisure"],
            "revenue": [100.0, 200.5, 150.25],
        }
    )
    return RESULT_STORE.put("test", df)


def _call(result_id, chart_type, x, y, title="t"):
    return create_chart.func(
        result_id,
        chart_type,
        x,
        y,
        config={"configurable": {"thread_id": "test"}},
        title=title,
    )


def test_bar_chart_saved(chart_dir, cached_result):
    out = _call(cached_result, "bar", "category", "revenue")
    assert out.startswith("chart saved: ")
    path = out.splitlines()[0][len("chart saved: "):]
    assert (chart_dir / path.split("/")[-1].split("\\")[-1]).exists()


def test_line_chart_saved(chart_dir, cached_result):
    out = _call(cached_result, "line", "category", "revenue")
    assert out.startswith("chart saved: ")


def test_pie_chart_saved(chart_dir, cached_result):
    out = _call(cached_result, "pie", "category", "revenue")
    assert out.startswith("chart saved: ")


def test_missing_result_id_reports_error(chart_dir):
    out = _call("r999999", "bar", "a", "b")
    assert out.startswith("ERROR:") and "not found" in out


def test_bad_chart_type(chart_dir, cached_result):
    out = _call(cached_result, "scatter3d", "category", "revenue")
    assert "chart_type must be" in out


def test_bad_column(chart_dir, cached_result):
    out = _call(cached_result, "bar", "nope", "revenue")
    assert "not in result columns" in out


def test_non_numeric_y_rejected(chart_dir, cached_result):
    df = pd.DataFrame({"cat": ["a", "b"], "label": ["x", "y"]})
    rid = RESULT_STORE.put("test", df)
    out = _call(rid, "bar", "cat", "label")
    assert "not fully numeric" in out


def test_too_many_rows_rejected(chart_dir):
    df = pd.DataFrame({"x": [f"r{i}" for i in range(60)], "y": range(60)})
    rid = RESULT_STORE.put("test", df)
    out = _call(rid, "bar", "x", "y")
    assert "aggregate it in SQL" in out


def test_pie_groups_many_slices(chart_dir):
    n = 20
    df = pd.DataFrame({"x": [f"c{i}" for i in range(n)], "y": [1.0] * n})
    rid = RESULT_STORE.put("test", df)
    out = _call(rid, "pie", "x", "y")
    assert out.startswith("chart saved: ")
