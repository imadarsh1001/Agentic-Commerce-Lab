"""DuckDB access: lazy build, sandboxed agent connections, per-call cursors."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import duckdb

from multi_agent_ecommerce import config
from multi_agent_ecommerce.data.loader import build_warehouse

logger = logging.getLogger(__name__)

_build_lock = threading.Lock()
_agent_conn: duckdb.DuckDBPyConnection | None = None
_agent_conn_path: Path | None = None
_agent_conn_lock = threading.Lock()


def ensure_db(db_path: Path | None = None) -> Path:
    """Return the warehouse path, building it first if missing.

    The build writes to a temp file and atomically renames, so concurrent
    callers never observe a half-built database.
    """
    db_path = Path(db_path or config.DB_PATH)
    if db_path.exists():
        return db_path
    with _build_lock:
        if db_path.exists():  # re-check inside the lock
            return db_path
        tmp = db_path.with_name(db_path.name + ".tmp")
        logger.info("building warehouse at %s", db_path)
        build_warehouse(tmp)
        os.replace(tmp, db_path)
    return db_path


def agent_connection(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Process-wide sandboxed read-only connection for agent queries.

    ``enable_external_access=False`` blocks file/http reads that a plain
    ``read_only=True`` connection would still allow (read_csv_auto, glob…).
    """
    global _agent_conn, _agent_conn_path
    db_path = Path(db_path or config.DB_PATH)
    with _agent_conn_lock:
        if _agent_conn is None or _agent_conn_path != db_path:
            _agent_conn = duckdb.connect(
                str(db_path),
                read_only=True,
                config={
                    "enable_external_access": False,
                    "memory_limit": config.SQL_MEMORY_LIMIT,
                },
            )
            _agent_conn_path = db_path
        return _agent_conn


def cursor(db_path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Fresh cursor per query — safe to use from concurrent threads."""
    return agent_connection(db_path).cursor()
