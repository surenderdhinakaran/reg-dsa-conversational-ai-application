"""Row writes to the analytics tables: one turn with its steps, ratings, retention.

Called from the background writer (``writer.py``) and journal recovery, never
from a chat request.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Any

from .db import connect, transaction, utc_now_iso, write_transaction
from .schema import CALL_INSERT, STEP_COLUMNS, TURN_COLUMNS, call_rows_for_step

_TURN_INSERT = (
    f"INSERT INTO chatbot_turn_analytics ({', '.join(TURN_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in TURN_COLUMNS)}) ON CONFLICT(turn_id) "
)
_TURN_UPDATE = ", ".join(f"{c} = excluded.{c}" for c in TURN_COLUMNS if c not in ("turn_id", "user_rating"))
_STEP_UPSERT = (
    f"INSERT INTO chatbot_step_analytics ({', '.join(STEP_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in STEP_COLUMNS)}) ON CONFLICT(step_id) DO UPDATE SET "
    + ", ".join(f"{c} = excluded.{c}" for c in STEP_COLUMNS if c != "step_id")
)


def write_turn(
    db_path: str,
    turn: dict[str, Any],
    steps: list[dict[str, Any]],
    *,
    overwrite: bool = True,
) -> None:
    """Upsert one turn and its steps in a single durable transaction.

    A rating already stored on the turn is kept. With ``overwrite=False`` an
    existing turn row is left untouched (used for recovered, incomplete turns).
    """
    with closing(connect(db_path)) as conn:
        conn.execute("PRAGMA synchronous=FULL;")  # must precede BEGIN
        with transaction(conn):
            _upsert_turn(conn, turn, steps, overwrite=overwrite)


def _upsert_turn(
    conn: sqlite3.Connection, turn: dict[str, Any], steps: list[dict[str, Any]], *, overwrite: bool
) -> None:
    conflict = f"DO UPDATE SET {_TURN_UPDATE}" if overwrite else "DO NOTHING"
    conn.execute(_TURN_INSERT + conflict, tuple(_turn_value(turn, col) for col in TURN_COLUMNS))
    if not steps:
        return
    conn.executemany(_STEP_UPSERT, [tuple(_step_value(step, col) for col in STEP_COLUMNS) for step in steps])
    conn.executemany(
        "DELETE FROM chatbot_llm_call_analytics WHERE step_id = ?",
        [(step.get("step_id"),) for step in steps],
    )
    calls = [
        row
        for step in steps
        for row in call_rows_for_step({**step, "turn_id": step.get("turn_id") or turn.get("turn_id")})
    ]
    if calls:
        conn.executemany(CALL_INSERT, calls)


# Values for NOT NULL columns a record may lack (for example a recovered turn).
_TURN_DEFAULTS: dict[str, Any] = {
    "status": "unknown",
    "has_sql_repaired": 0,
    "is_follow_up": 0,
    "total_latency_seconds": 0.0,
    "total_tokens": 0,
    "input_tokens_uncached": 0,
    "input_tokens_cached": 0,
    "output_tokens_thinking": 0,
    "output_tokens_answer": 0,
    "total_cost_usd": 0.0,
}
_STEP_DEFAULTS: dict[str, Any] = {
    "step_order": 0,
    "step_name": "unknown",
    "latency_seconds": 0.0,
    "input_tokens": 0,
    "output_tokens": 0,
    "cached_tokens": 0,
    "thinking_tokens": 0,
    "cost_usd": 0.0,
    "step_status": "unknown",
}


def _turn_value(turn: dict[str, Any], column: str) -> Any:
    value = turn.get(column)
    if value is None:
        if column == "created_at":
            return utc_now_iso()
        return _TURN_DEFAULTS.get(column)
    return value


def _step_value(step: dict[str, Any], column: str) -> Any:
    if column == "priced":
        return 1 if step.get("priced", 1) else 0
    value = step.get(column)
    if value is None:
        if column == "created_at":
            return utc_now_iso()
        return _STEP_DEFAULTS.get(column)
    return value


def set_turn_rating(db_path: str, turn_id: str, user_email: str, rating: int) -> str:
    """Store a rating on the user's own turn. Returns 'ok', 'not_found' or 'forbidden'."""
    conn = connect(db_path)
    try:
        row = conn.execute("SELECT user_email FROM chatbot_turn_analytics WHERE turn_id = ?", (turn_id,)).fetchone()
        if row is None:
            return "not_found"
        if (row[0] or "").strip().lower() != (user_email or "").strip().lower():
            return "forbidden"
        conn.execute("UPDATE chatbot_turn_analytics SET user_rating = ? WHERE turn_id = ?", (rating, turn_id))
        return "ok"
    finally:
        conn.close()


def purge_older_than(db_path: str, days: int) -> int:
    """Delete turns (with their steps and calls) older than ``days``. Returns turns deleted."""
    if days <= 0:
        return 0
    cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    old_turns = "(SELECT turn_id FROM chatbot_turn_analytics WHERE created_at < ?)"
    with write_transaction(db_path) as conn:
        conn.execute(f"DELETE FROM chatbot_llm_call_analytics WHERE turn_id IN {old_turns}", (cutoff,))
        conn.execute(f"DELETE FROM chatbot_step_analytics WHERE turn_id IN {old_turns}", (cutoff,))
        return conn.execute("DELETE FROM chatbot_turn_analytics WHERE created_at < ?", (cutoff,)).rowcount
