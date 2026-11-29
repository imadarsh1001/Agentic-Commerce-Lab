"""Sandboxed read-only SQL execution for agents.

Defense in depth:
  1. DuckDB opened ``read_only=True`` with ``enable_external_access=False``
     and a ``memory_limit`` (see warehouse.agent_connection).
  2. sqlglot ALLOWLIST — exactly one statement, and only SELECT / WITH (CTE)
     / set operations. INSERT, DDL, ATTACH, PRAGMA, COPY… are rejected.
  3. Auto-LIMIT so unbounded scans can't return the world.
  4. Query runs in a worker thread; the cursor is ``interrupt()``-ed after
     a timeout so hung queries can't freeze the UI.
  5. A fresh ``.cursor()`` per call — no shared result state across threads.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from typing import Any

import duckdb
import sqlglot
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from sqlglot import expressions as exp

from multi_agent_ecommerce import config
from multi_agent_ecommerce.data import warehouse

logger = logging.getLogger(__name__)

ALLOWED_STATEMENTS: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Except,
    exp.Intersect,
)
AUTO_LIMIT = 1000


class SqlValidationError(ValueError):
    """Query rejected by the allowlist."""


class QueryTimeoutError(RuntimeError):
    """Query exceeded the timeout and was interrupted."""


def validate_and_prepare(query: str) -> str:
    """Allowlist-check ``query`` and append AUTO_LIMIT if missing."""
    statements = sqlglot.parse(query, read="duckdb")
    if len(statements) != 1 or statements[0] is None:
        raise SqlValidationError(
            f"exactly one SQL statement allowed, got {len(statements)}"
        )
    tree = statements[0]
    if not isinstance(tree, ALLOWED_STATEMENTS):
        raise SqlValidationError(
            f"only SELECT / WITH (CTE) / UNION-style queries are allowed; "
            f"got statement type '{tree.key}'"
        )
    if tree.args.get("limit") is None:
        tree = tree.limit(AUTO_LIMIT)
    return tree.sql(dialect="duckdb")


def run_query(query: str, thread_id: str = "_default") -> dict[str, Any]:
    """Validate, execute and cache a query.

    Returns ``{"ok": True, "df": ..., "result_id": ...}`` or
    ``{"ok": False, "error": ...}`` — errors are returned, never raised,
    so the agent can read them and self-correct.
    """
    try:
        sql = validate_and_prepare(query)
    except SqlValidationError as e:
        logger.info("rejected query: %s", e)
        return {"ok": False, "error": f"SQL rejected: {e}"}

    cur = warehouse.cursor()
    try:
        df = _execute_with_timeout(cur, sql, config.SQL_TIMEOUT_S)
    except QueryTimeoutError as e:
        return {"ok": False, "error": str(e)}
    except duckdb.Error as e:
        logger.info("query failed: %s", str(e).splitlines()[0])
        return {"ok": False, "error": f"SQL error: {e}"}
    finally:
        try:
            cur.close()
        except duckdb.Error:
            pass

    result_id = RESULT_STORE.put(thread_id, df)
    logger.info("query ok: %s -> %s (%d rows)", sql[:80], result_id, len(df))
    return {"ok": True, "df": df, "result_id": result_id}


def _execute_with_timeout(cur: duckdb.DuckDBPyConnection, sql: str, timeout_s: float):
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["df"] = cur.execute(sql).df()
        except BaseException as e:  # noqa: BLE001 — propagated to caller thread
            outcome["error"] = e

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        try:
            cur.interrupt()
        except duckdb.Error:
            pass
        worker.join(5)
        raise QueryTimeoutError(
            f"query exceeded {timeout_s:g}s and was interrupted; "
            f"aggregate more / scan less"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome["df"]


class ResultStore:
    """Per-thread cache of full query results, addressable by ``result_id``."""

    def __init__(self, max_results_per_thread: int) -> None:
        self._max = max_results_per_thread
        self._by_thread: dict[str, OrderedDict[str, "Any"]] = {}
        self._seq = 0

    def put(self, thread_id: str, df: Any) -> str:
        bucket = self._by_thread.setdefault(thread_id, OrderedDict())
        self._seq += 1
        result_id = f"r{self._seq}"
        bucket[result_id] = df
        while len(bucket) > self._max:
            bucket.popitem(last=False)
        return result_id

    def get(self, thread_id: str, result_id: str) -> Any:
        return self._by_thread.get(thread_id, {}).get(result_id)


RESULT_STORE = ResultStore(config.RESULT_CACHE_SIZE)


def preview(df: Any) -> str:
    """Markdown preview of a result frame (head rows + shape)."""
    head = df.head(config.SQL_PREVIEW_ROWS).to_markdown(index=False)
    return f"[{len(df)} rows x {len(df.columns)} cols]\n\n{head}"


from langchain_core.messages import ToolMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langchain_core.tools import tool  # noqa: E402


@tool
def run_sql(query: str, config: RunnableConfig) -> str:
    """Execute a read-only analytics query against the Olist DuckDB warehouse.

    DuckDB dialect. Exactly one statement; only SELECT / WITH (CTE) / UNION
    style queries are allowed (a LIMIT is added automatically if missing).
    Returns a markdown preview (up to 25 rows) plus a ``result_id`` that the
    chart agent can reference for full results. SQL errors are returned as
    text so you can fix and retry.
    """
    thread_id = (config or {}).get("configurable", {}).get("thread_id", "_default")
    result = run_query(query, thread_id=thread_id)
    if not result["ok"]:
        return result["error"]
    return f"{preview(result['df'])}\n\nresult_id: {result['result_id']}"
