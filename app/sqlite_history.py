from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Optional


logger = logging.getLogger(__name__)


class SQLiteHistoryStore:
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
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chat_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        email TEXT,
                        question TEXT NOT NULL,
                        answer TEXT,
                        sql TEXT,
                        rows_sample TEXT,
                        summary TEXT,
                        columns TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history(session_id, created_at)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_chat_history_email ON chat_history(email, created_at)"
                )
        except Exception:
            logger.exception("SQLite history init failed")

    def append(
        self,
        session_id: str,
        email: Optional[str],
        question: str,
        answer: Optional[str] = None,
        sql: Optional[str] = None,
        rows_sample: Optional[list[dict[str, Any]]] = None,
        summary: Optional[str] = None,
        columns: Optional[list[str]] = None,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        rows_json = json.dumps(rows_sample or [], ensure_ascii=True) if rows_sample is not None else None
        columns_json = json.dumps(columns or [], ensure_ascii=True) if columns is not None else None
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO chat_history (
                        session_id, email, question, answer, sql,
                        rows_sample, summary, columns, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        email,
                        question,
                        answer,
                        sql,
                        rows_json,
                        summary,
                        columns_json,
                        created_at,
                    ),
                )
        except Exception:
            logger.exception("SQLite history append failed")
