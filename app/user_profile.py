from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Optional

logger = logging.getLogger(__name__)


class UserProfileStore:
    """Durable, per-user profile derived from the persisted chat history.

    Shares the SQLite database used by ``SQLiteHistoryStore`` (which already
    stores every interaction keyed by email). This store reads that history to
    build a lightweight profile and persists the derived summary/signals in a
    companion ``user_profile`` table so the hot path only does a single indexed
    read. The profile personalizes how insights are framed; it never influences
    SQL generation.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        path = Path(self._db_path)
        if path.parent:
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self._connect() as conn:
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_profile (
                        email TEXT PRIMARY KEY,
                        summary TEXT,
                        query_count INTEGER NOT NULL DEFAULT 0,
                        signals TEXT,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
        except Exception:
            logger.exception("User profile store init failed")

    @staticmethod
    def _normalize_email(email: Optional[str]) -> str:
        return (email or "").strip().lower()

    def query_count(self, email: Optional[str]) -> int:
        """Total answered interactions for this user (from chat history)."""
        norm = self._normalize_email(email)
        if not norm:
            return 0
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM chat_history WHERE LOWER(email) = ?",
                    (norm,),
                ).fetchone()
                return int(row["n"]) if row else 0
        except Exception:
            logger.exception("User profile query_count failed")
            return 0

    def recent_interactions(self, email: Optional[str], limit: int) -> list[dict[str, Any]]:
        """Most recent {question, sql, columns} rows for this user, newest first."""
        norm = self._normalize_email(email)
        if not norm:
            return []
        limit = max(1, int(limit))
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT question, sql, columns
                    FROM chat_history
                    WHERE LOWER(email) = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (norm, limit),
                ).fetchall()
        except Exception:
            logger.exception("User profile recent_interactions failed")
            return []
        interactions: list[dict[str, Any]] = []
        for row in rows:
            columns: list[str] = []
            raw_columns = row["columns"]
            if raw_columns:
                try:
                    parsed = json.loads(raw_columns)
                    if isinstance(parsed, list):
                        columns = [str(col) for col in parsed]
                except Exception:
                    columns = []
            interactions.append(
                {
                    "question": row["question"] or "",
                    "sql": row["sql"] or "",
                    "columns": columns,
                }
            )
        return interactions

    def get_summary(self, email: Optional[str]) -> str:
        """The stored profile summary text, or '' if none yet."""
        norm = self._normalize_email(email)
        if not norm:
            return ""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT summary FROM user_profile WHERE email = ?",
                    (norm,),
                ).fetchone()
                return (row["summary"] or "").strip() if row else ""
        except Exception:
            logger.exception("User profile get_summary failed")
            return ""

    def upsert(self, email: Optional[str], summary: str, query_count: int, signals: dict[str, Any]) -> None:
        norm = self._normalize_email(email)
        if not norm:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO user_profile (email, summary, query_count, signals, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(email) DO UPDATE SET
                        summary = excluded.summary,
                        query_count = excluded.query_count,
                        signals = excluded.signals,
                        updated_at = excluded.updated_at
                    """,
                    (
                        norm,
                        (summary or "").strip(),
                        int(query_count),
                        json.dumps(signals or {}, ensure_ascii=True),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        except Exception:
            logger.exception("User profile upsert failed")


# Columns that carry no analytical signal about what the user cares about.
_SIGNAL_STOP_COLUMNS = {"EMAILID", "FINANCIALYEAR", "FINANCIALQUARTER", "FY_MONTHNO", "CALENDARMTH"}


def build_profile_signals(interactions: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically derive focus signals from a user's recent interactions.

    No LLM: just counts which result columns recur and keeps recent questions.
    """
    column_counter: Counter[str] = Counter()
    for item in interactions:
        for col in item.get("columns") or []:
            upper = str(col).upper()
            if upper in _SIGNAL_STOP_COLUMNS:
                continue
            column_counter[upper] += 1
    top_columns = [col for col, _ in column_counter.most_common(8)]
    recent_questions = [item.get("question", "") for item in interactions if item.get("question")][:10]
    return {
        "top_columns": top_columns,
        "recent_questions": recent_questions,
        "interactions_considered": len(interactions),
    }
