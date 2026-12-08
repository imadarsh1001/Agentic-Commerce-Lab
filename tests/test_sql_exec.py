"""Sandboxed run_sql tests: allowlist, auto-limit, timeout, error feedback."""

import time

import pytest

from multi_agent_ecommerce import config
from multi_agent_ecommerce.data import warehouse
from multi_agent_ecommerce.tools.sql_exec import (
    RESULT_STORE,
    SqlValidationError,
    preview,
    run_query,
    validate_and_prepare,
)


@pytest.fixture(scope="module")
def db_path(tmp_path_factory):
    from multi_agent_ecommerce.data.loader import build_warehouse

    path = tmp_path_factory.mktemp("wh") / "olist.duckdb"
    build_warehouse(path)
    return path


@pytest.fixture(autouse=True)
def _use_temp_db(db_path, monkeypatch):
    # run_query resolves config.DB_PATH through warehouse.cursor(); without this
    # patch the tests silently hit the developer's real warehouse.
    monkeypatch.setattr(config, "DB_PATH", db_path)


# --- allowlist -------------------------------------------------------

@pytest.mark.parametrize(
    "bad_sql",
    [
        "INSERT INTO orders SELECT * FROM orders",
        "UPDATE orders SET order_status = 'x'",
        "DELETE FROM orders",
        "DROP TABLE orders",
        "CREATE TABLE hacked (x INT)",
        "ALTER TABLE orders ADD COLUMN x INT",
        "ATTACH 'other.db' AS other",
        "PRAGMA database_list",
        "COPY orders TO 'out.csv'",
        "SELECT 1; SELECT 2",
        "SELECT * FROM orders; DROP TABLE orders",
    ],
)
def test_allowlist_rejects_non_select(bad_sql):
    with pytest.raises(SqlValidationError):
        validate_and_prepare(bad_sql)


@pytest.mark.parametrize(
    "good_sql",
    [
        "SELECT 1",
        "WITH t AS (SELECT 1 AS x) SELECT * FROM t",
        "SELECT order_id FROM orders UNION SELECT order_id FROM orders",
        "SELECT 1 EXCEPT SELECT 2",
    ],
)
def test_allowlist_accepts_select_family(good_sql):
    validate_and_prepare(good_sql)


def test_read_csv_auto_rejected_via_allowlist():
    # even if external access were on, table functions inside SELECT would
    # parse as SELECT — ensure they still fail at DuckDB level (external off)
    result = run_query("SELECT * FROM read_csv_auto('C:/does-not-matter.csv')")
    assert not result["ok"]
    assert "SQL error" in result["error"] or "External" in result["error"]


# --- auto-limit ------------------------------------------------------

def test_missing_limit_is_appended():
    prepared = validate_and_prepare("SELECT * FROM orders")
    assert "LIMIT 1000" in prepared.upper()


def test_existing_limit_respected():
    prepared = validate_and_prepare("SELECT * FROM orders LIMIT 5")
    assert "LIMIT 5" in prepared.upper()
    assert "LIMIT 1000" not in prepared.upper()


# --- execution -------------------------------------------------------

def test_query_ok_and_cached(db_path):
    warehouse.ensure_db(db_path)
    result = run_query(
        "SELECT order_status, COUNT(*) AS n FROM orders_enriched "
        "GROUP BY order_status ORDER BY n DESC"
    )
    assert result["ok"]
    assert len(result["df"]) == 8  # eight distinct statuses
    assert RESULT_STORE.get("_default", result["result_id"]) is not None


def test_error_returned_verbatim(db_path):
    warehouse.ensure_db(db_path)
    result = run_query("SELECT nope FROM orders_enriched")
    assert not result["ok"]
    assert "nope" in result["error"].lower() or "Binder" in result["error"]


def test_timeout_interrupts_hung_query(db_path):
    warehouse.ensure_db(db_path)
    # infinite recursive CTE: DuckDB optimizes away naive cross-join COUNTs
    # over range(), but it cannot shortcut unbounded recursion
    slow = "WITH RECURSIVE t(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM t) SELECT COUNT(*) FROM t"
    started = time.monotonic()
    result = run_query(slow)
    elapsed = time.monotonic() - started
    assert not result["ok"]
    assert "interrupted" in result["error"]
    assert elapsed < 60


def test_preview_is_markdown_with_shape(db_path):
    warehouse.ensure_db(db_path)
    df = run_query("SELECT order_status FROM orders LIMIT 3")["df"]
    text = preview(df)
    assert text.startswith("[3 rows x 1 cols]")
    assert "|" in text


def test_preview_keeps_large_floats_out_of_scientific_notation():
    import pandas as pd

    text = preview(pd.DataFrame({"revenue": [6921535.24]}))
    assert "6921535.24" in text
