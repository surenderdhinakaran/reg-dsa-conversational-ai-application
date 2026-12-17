"""SQLite plumbing shared by every analytics module.

Analytics tables live in the chat-history database (CHAT_HISTORY_DB). Each
operation opens its own short-lived connection in autocommit mode and wraps
writes in an explicit ``BEGIN IMMEDIATE`` transaction, so several worker
processes can write safely at once.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from typing import Any

BUSY_TIMEOUT_MS = 5000
CONNECT_TIMEOUT_S = 30


def connect(db_path: str, *, rows: bool = False) -> sqlite3.Connection:
    """Open an autocommit connection; ``rows=True`` returns ``sqlite3.Row`` objects."""
    conn = sqlite3.connect(db_path, timeout=CONNECT_TIMEOUT_S, isolation_level=None)
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS};")
    if rows:
        conn.row_factory = sqlite3.Row
    return conn


def connect_read_only(db_path: str) -> sqlite3.Connection:
    """Connection for API reads; may be used from another thread (streamed CSV)."""
    conn = sqlite3.connect(db_path, timeout=CONNECT_TIMEOUT_S, check_same_thread=False)
    conn.execute("PRAGMA query_only=ON")
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """``BEGIN IMMEDIATE`` ... ``COMMIT``, rolled back if the block raises."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


@contextmanager
def write_transaction(db_path: str, *, rows: bool = False) -> Iterator[sqlite3.Connection]:
    """Open a connection, run the block in one transaction, and close it."""
    with closing(connect(db_path, rows=rows)) as conn, transaction(conn):
        yield conn


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def non_negative_int(value: Any) -> int:
    """Token counts from untrusted payloads: anything unusable becomes 0."""
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None
