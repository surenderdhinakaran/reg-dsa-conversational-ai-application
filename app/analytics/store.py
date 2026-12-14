"""SQLite storage for chatbot analytics, with a crash-safe local journal.

Tables live in the chat-history database (CHAT_HISTORY_DB).

Write path (a chat turn never waits on SQLite and never fails because of it):

1. When a pipeline step ends, its row is appended to this process's journal
   file and flushed to disk (``os.fsync``). When the turn ends, the whole turn
   is appended the same way, then queued in memory.
2. One background thread per process copies queued turns into SQLite. Writes
   are idempotent upserts, so writing the same turn twice is harmless.
3. Recovery:
   - SQLite write fails or the queue is full -> the turn is still in the
     journal; the writer replays its own journal once it is idle again.
   - The process dies (crash, kill, worker recycle) -> its journal stays on
     disk. Any live process finds journals whose owner is gone (their lock file
     is no longer held), replays them, and deletes them. A turn that has steps
     but no final turn record is saved with status ``interrupted``, so the cost
     of the LLM calls it made is not lost.
4. When this process's queue is empty, nothing is pending and no turn is in
   flight, the journal is rotated (deleted and started fresh) once it grows
   past a size limit, so it never grows without bound.

What can still be lost: a step that was running at the instant of a crash, and
everything if the disk itself is lost.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .price_registry import DEFAULT_SEED_FILE, apply_seed, create_registry_tables
from .providers import infer_provider

logger = logging.getLogger(__name__)

TURN_COLUMNS = (
    "turn_id",
    "session_id",
    "user_id",
    "user_name",
    "user_email",
    "department",
    "work_country",
    "question_text",
    "subject_area",
    "status",
    "has_sql_repaired",
    "is_follow_up",
    "total_latency_seconds",
    "total_tokens",
    "input_tokens_uncached",
    "input_tokens_cached",
    "output_tokens_thinking",
    "output_tokens_answer",
    "total_cost_usd",
    "user_rating",
    "created_at",
    "generated_sql",
    "answer_text",
)

STEP_COLUMNS = (
    "step_id",
    "turn_id",
    "step_order",
    "step_name",
    "model_name",
    "latency_seconds",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "thinking_tokens",
    "cost_usd",
    "priced",
    "step_status",
    "error_message",
    "step_detail_json",
    "created_at",
)

CALL_COLUMNS = (
    "call_id",
    "step_id",
    "turn_id",
    "call_order",
    "step_name",
    "provider",
    "requested_model",
    "response_model",
    "billed_model",
    "rerouted",
    "service_tier",
    "status",
    "error_message",
    "latency_seconds",
    "input_tokens_uncached",
    "input_tokens_cached",
    "input_tokens_cache_write",
    "output_tokens_thinking",
    "output_tokens_answer",
    "cost_usd",
    "input_cost_usd",
    "cached_input_cost_usd",
    "cache_write_cost_usd",
    "output_cost_usd",
    "priced",
    "price_id",
    "price_source",
    "input_per_million",
    "cached_input_per_million",
    "output_per_million",
    "created_at",
)

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS chatbot_turn_analytics (
        turn_id TEXT PRIMARY KEY,
        session_id TEXT,
        user_id TEXT,
        user_name TEXT,
        user_email TEXT,
        department TEXT,
        work_country TEXT,
        question_text TEXT,
        subject_area TEXT,
        status TEXT NOT NULL,
        has_sql_repaired INTEGER NOT NULL DEFAULT 0,
        is_follow_up INTEGER NOT NULL DEFAULT 0,
        total_latency_seconds REAL NOT NULL DEFAULT 0,
        total_tokens INTEGER NOT NULL DEFAULT 0,
        input_tokens_uncached INTEGER NOT NULL DEFAULT 0,
        input_tokens_cached INTEGER NOT NULL DEFAULT 0,
        output_tokens_thinking INTEGER NOT NULL DEFAULT 0,
        output_tokens_answer INTEGER NOT NULL DEFAULT 0,
        total_cost_usd REAL NOT NULL DEFAULT 0,
        user_rating INTEGER,
        created_at TEXT NOT NULL,
        generated_sql TEXT,
        answer_text TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_turn_analytics_created ON chatbot_turn_analytics(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_analytics_user ON chatbot_turn_analytics(user_email, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_analytics_session ON chatbot_turn_analytics(session_id, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_analytics_status ON chatbot_turn_analytics(status, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_turn_analytics_subject ON chatbot_turn_analytics(subject_area, created_at)",
    """
    CREATE TABLE IF NOT EXISTS chatbot_step_analytics (
        step_id TEXT PRIMARY KEY,
        turn_id TEXT NOT NULL REFERENCES chatbot_turn_analytics(turn_id) ON DELETE CASCADE,
        step_order INTEGER NOT NULL,
        step_name TEXT NOT NULL,
        model_name TEXT,
        latency_seconds REAL NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        cached_tokens INTEGER NOT NULL DEFAULT 0,
        thinking_tokens INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0,
        priced INTEGER NOT NULL DEFAULT 1,
        step_status TEXT NOT NULL,
        error_message TEXT,
        step_detail_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_step_analytics_turn ON chatbot_step_analytics(turn_id, step_order)",
    "CREATE INDEX IF NOT EXISTS idx_step_analytics_name ON chatbot_step_analytics(step_name, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_step_analytics_model ON chatbot_step_analytics(model_name, created_at)",
    # One row per LLM request. Derived from each step's llm_calls JSON on every
    # write, so the journal format is unchanged; this is what cost queries read.
    """
    CREATE TABLE IF NOT EXISTS chatbot_llm_call_analytics (
        call_id TEXT PRIMARY KEY,
        step_id TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        call_order INTEGER NOT NULL DEFAULT 0,
        step_name TEXT,
        provider TEXT,
        requested_model TEXT,
        response_model TEXT,
        billed_model TEXT NOT NULL DEFAULT '',
        rerouted INTEGER NOT NULL DEFAULT 0,
        service_tier TEXT,
        status TEXT NOT NULL DEFAULT 'success',
        error_message TEXT,
        latency_seconds REAL,
        input_tokens_uncached INTEGER NOT NULL DEFAULT 0,
        input_tokens_cached INTEGER NOT NULL DEFAULT 0,
        input_tokens_cache_write INTEGER NOT NULL DEFAULT 0,
        output_tokens_thinking INTEGER NOT NULL DEFAULT 0,
        output_tokens_answer INTEGER NOT NULL DEFAULT 0,
        cost_usd REAL NOT NULL DEFAULT 0,
        input_cost_usd REAL NOT NULL DEFAULT 0,
        cached_input_cost_usd REAL NOT NULL DEFAULT 0,
        cache_write_cost_usd REAL NOT NULL DEFAULT 0,
        output_cost_usd REAL NOT NULL DEFAULT 0,
        priced INTEGER NOT NULL DEFAULT 1,
        price_id INTEGER,
        price_source TEXT,
        input_per_million REAL,
        cached_input_per_million REAL,
        output_per_million REAL,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_turn ON chatbot_llm_call_analytics(turn_id, step_id, call_order)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_step ON chatbot_llm_call_analytics(step_id)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_billed ON chatbot_llm_call_analytics(billed_model, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_requested ON chatbot_llm_call_analytics(requested_model, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_unpriced ON chatbot_llm_call_analytics(billed_model) WHERE priced = 0",
)

# (column, type) pairs added after the initial schema. Fixed names only - never
# user input - so formatting them into ALTER TABLE is safe.
_ADDED_TURN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("generated_sql", "TEXT"),
    ("answer_text", "TEXT"),
)
_ADDED_STEP_COLUMNS: tuple[tuple[str, str], ...] = (
    ("priced", "INTEGER NOT NULL DEFAULT 1"),
)
_ADDED_CALL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("service_tier", "TEXT"),
)
_POST_MIGRATION = (
    "CREATE INDEX IF NOT EXISTS idx_step_analytics_unpriced ON chatbot_step_analytics(priced) WHERE priced = 0",
)


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _add_columns(conn: sqlite3.Connection, table: str, columns: Iterable[tuple[str, str]]) -> list[str]:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    added = []
    for column, ddl in columns:
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
            added.append(column)
    return added


def _configured_seed_file() -> str | None:
    try:
        from ..config import settings

        return settings.pricing_seed_file or None
    except Exception:
        return str(DEFAULT_SEED_FILE)


def ensure_analytics_schema(db_path: str, *, seed_file: str | Path | None | bool = True) -> None:
    """Create the analytics and price tables, migrate, backfill and seed. Idempotent.

    ``seed_file=True`` uses PRICING_SEED_FILE; ``None``/``False`` skips seeding.
    """
    path = Path(db_path)
    if path.parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    if seed_file is True:
        seed_file = _configured_seed_file()
    conn = _connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("BEGIN IMMEDIATE")
        had_calls_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'chatbot_llm_call_analytics'"
        ).fetchone() is not None
        for statement in _SCHEMA:
            conn.execute(statement)
        create_registry_tables(conn)
        _add_columns(conn, "chatbot_turn_analytics", _ADDED_TURN_COLUMNS)
        if "priced" in _add_columns(conn, "chatbot_step_analytics", _ADDED_STEP_COLUMNS):
            # Rows written before the column existed carry the flag in their JSON.
            conn.execute(
                "UPDATE chatbot_step_analytics SET priced = 0 "
                "WHERE json_valid(step_detail_json) AND json_extract(step_detail_json, '$.priced') = 0"
            )
        if had_calls_table:
            _add_columns(conn, "chatbot_llm_call_analytics", _ADDED_CALL_COLUMNS)
        for statement in _POST_MIGRATION:
            conn.execute(statement)
        if not had_calls_table:
            backfilled = _backfill_calls(conn)
            if backfilled:
                logger.info("Analytics: backfilled %d LLM call rows from step history", backfilled)
        if seed_file:
            apply_seed(conn, seed_file)
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def _backfill_calls(conn: sqlite3.Connection) -> int:
    count = 0
    cursor = conn.execute(
        "SELECT step_id, turn_id, step_name, step_detail_json, created_at FROM chatbot_step_analytics "
        "WHERE step_detail_json IS NOT NULL"
    )
    while rows := cursor.fetchmany(1000):
        batch = [call for row in rows for call in call_rows_for_step(dict(zip(
            ("step_id", "turn_id", "step_name", "step_detail_json", "created_at"), row
        )))]
        if batch:
            conn.executemany(_CALL_INSERT, batch)
            count += len(batch)
    return count


def _float_or_none(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _int0(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def call_rows_for_step(step: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Rows for chatbot_llm_call_analytics from a step row's ``llm_calls`` JSON.

    Works for calls recorded before requested/response models were tracked:
    their single ``model`` becomes both requested and billed model.
    """
    raw = step.get("step_detail_json")
    if not raw:
        return []
    try:
        detail = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return []
    calls = (detail or {}).get("llm_calls") or []
    rows = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            continue
        billed = call.get("model") or call.get("response_model") or call.get("requested_model") or ""
        requested = call.get("requested_model") or billed
        price = call.get("price") or {}
        record = {
            "call_id": call.get("call_id") or f"{step.get('step_id')}:{index}",
            "step_id": step.get("step_id"),
            "turn_id": step.get("turn_id"),
            "call_order": index + 1,
            "step_name": step.get("step_name"),
            "provider": call.get("provider") or infer_provider(billed),
            "requested_model": requested or None,
            "response_model": call.get("response_model"),
            "billed_model": billed,
            "rerouted": 1 if call.get("rerouted") else 0,
            "service_tier": call.get("service_tier"),
            "status": call.get("status") or "success",
            "error_message": call.get("error"),
            "latency_seconds": _float_or_none(call.get("latency_seconds")),
            "input_tokens_uncached": _int0(call.get("input_tokens_uncached")),
            "input_tokens_cached": _int0(call.get("input_tokens_cached")),
            "input_tokens_cache_write": _int0(call.get("input_tokens_cache_write")),
            "output_tokens_thinking": _int0(call.get("output_tokens_thinking")),
            "output_tokens_answer": _int0(call.get("output_tokens_answer")),
            "cost_usd": _float_or_none(call.get("cost_usd")) or 0.0,
            "input_cost_usd": _float_or_none(call.get("input_cost_usd")) or 0.0,
            "cached_input_cost_usd": _float_or_none(call.get("cached_input_cost_usd")) or 0.0,
            "cache_write_cost_usd": _float_or_none(call.get("cache_write_cost_usd")) or 0.0,
            "output_cost_usd": _float_or_none(call.get("output_cost_usd")) or 0.0,
            "priced": 1 if call.get("priced", True) else 0,
            "price_id": price.get("price_id"),
            "price_source": price.get("source"),
            "input_per_million": _float_or_none(price.get("input_per_million")),
            "cached_input_per_million": _float_or_none(price.get("cached_input_per_million")),
            "output_per_million": _float_or_none(price.get("output_per_million")),
            "created_at": call.get("created_at") or step.get("created_at") or datetime.now(UTC).isoformat(),
        }
        rows.append(tuple(record[c] for c in CALL_COLUMNS))
    return rows


_CALL_INSERT = (
    f"INSERT OR REPLACE INTO chatbot_llm_call_analytics ({', '.join(CALL_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in CALL_COLUMNS)})"
)


_TURN_UPDATE = ", ".join(f"{c} = excluded.{c}" for c in TURN_COLUMNS if c not in ("turn_id", "user_rating"))
_STEP_UPDATE = ", ".join(f"{c} = excluded.{c}" for c in STEP_COLUMNS if c != "step_id")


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
    conn = _connect(db_path)
    try:
        conn.execute("PRAGMA synchronous=FULL;")
        conn.execute("BEGIN IMMEDIATE")
        conflict = f"DO UPDATE SET {_TURN_UPDATE}" if overwrite else "DO NOTHING"
        conn.execute(
            f"INSERT INTO chatbot_turn_analytics ({', '.join(TURN_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in TURN_COLUMNS)}) "
            f"ON CONFLICT(turn_id) {conflict}",
            tuple(_turn_value(turn, col) for col in TURN_COLUMNS),
        )
        if steps:
            conn.executemany(
                f"INSERT INTO chatbot_step_analytics ({', '.join(STEP_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in STEP_COLUMNS)}) "
                f"ON CONFLICT(step_id) DO UPDATE SET {_STEP_UPDATE}",
                [tuple(_step_value(step, col) for col in STEP_COLUMNS) for step in steps],
            )
            conn.executemany(
                "DELETE FROM chatbot_llm_call_analytics WHERE step_id = ?",
                [(step.get("step_id"),) for step in steps],
            )
            calls = [row for step in steps for row in call_rows_for_step({**step, "turn_id": step.get("turn_id") or turn.get("turn_id")})]
            if calls:
                conn.executemany(_CALL_INSERT, calls)
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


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
            return datetime.now(UTC).isoformat()
        return _TURN_DEFAULTS.get(column)
    return value


def _step_value(step: dict[str, Any], column: str) -> Any:
    if column == "priced":
        return 1 if step.get("priced", 1) else 0
    value = step.get(column)
    if value is None:
        if column == "created_at":
            return datetime.now(UTC).isoformat()
        return _STEP_DEFAULTS.get(column)
    return value


def set_turn_rating(db_path: str, turn_id: str, user_email: str, rating: int) -> str:
    """Store a rating on the user's own turn. Returns 'ok', 'not_found' or 'forbidden'."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT user_email FROM chatbot_turn_analytics WHERE turn_id = ?", (turn_id,)
        ).fetchone()
        if row is None:
            return "not_found"
        if (row[0] or "").strip().lower() != (user_email or "").strip().lower():
            return "forbidden"
        conn.execute("UPDATE chatbot_turn_analytics SET user_rating = ? WHERE turn_id = ?", (rating, turn_id))
        return "ok"
    finally:
        conn.close()


def purge_older_than(db_path: str, days: int) -> int:
    """Delete turns (and their steps) older than ``days``. Returns turns deleted."""
    if days <= 0:
        return 0
    cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "DELETE FROM chatbot_llm_call_analytics WHERE turn_id IN "
            "(SELECT turn_id FROM chatbot_turn_analytics WHERE created_at < ?)",
            (cutoff,),
        )
        conn.execute(
            "DELETE FROM chatbot_step_analytics WHERE turn_id IN "
            "(SELECT turn_id FROM chatbot_turn_analytics WHERE created_at < ?)",
            (cutoff,),
        )
        deleted = conn.execute("DELETE FROM chatbot_turn_analytics WHERE created_at < ?", (cutoff,)).rowcount
        conn.execute("COMMIT")
        return deleted
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


# --------------------------------------------------------------------------- journal


def _try_lock(handle: Any) -> bool:
    """Take an exclusive, non-blocking lock on an open file. Released when the process exits."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


class TelemetryJournal:
    """Append-only, fsync'd JSON-lines file owned by one process.

    Ownership is shown by holding an OS lock on ``<id>.lock``. A journal whose
    lock can be taken by someone else belongs to a process that has exited.
    """

    SUFFIX = ".jsonl"

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._open_new()

    def _open_new(self) -> None:
        self.journal_id = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self.path = self.directory / f"{self.journal_id}{self.SUFFIX}"
        self.lock_path = self.directory / f"{self.journal_id}.lock"
        self._lock_handle = open(self.lock_path, "a+b")  # noqa: SIM115 - held for the process lifetime
        if self.lock_path.stat().st_size == 0:
            self._lock_handle.write(b"\0")
            self._lock_handle.flush()
        if not _try_lock(self._lock_handle):
            raise OSError(f"cannot lock new journal {self.lock_path}")
        self._handle = open(self.path, "ab")  # noqa: SIM115

    def append(self, record: dict[str, Any]) -> bool:
        line = (json.dumps(record, ensure_ascii=True, default=str) + "\n").encode("utf-8")
        with self._lock:
            try:
                self._handle.write(line)
                self._handle.flush()
                os.fsync(self._handle.fileno())
                return True
            except OSError:
                logger.exception("Analytics journal append failed (%s)", self.path)
                return False

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def read(self) -> list[dict[str, Any]]:
        with self._lock:
            return read_journal_file(self.path)

    def rotate(self) -> None:
        """Delete this journal and start an empty one. Call only when nothing is pending."""
        with self._lock:
            self._close_files(delete=True)
            self._open_new()

    def close(self, *, delete: bool) -> None:
        with self._lock:
            self._close_files(delete=delete)

    def _close_files(self, *, delete: bool) -> None:
        try:
            self._handle.close()
        except OSError:
            pass
        _unlock(self._lock_handle)
        try:
            self._lock_handle.close()
        except OSError:
            pass
        if delete:
            for p in (self.path, self.lock_path):
                try:
                    p.unlink()
                except OSError:
                    pass


def read_journal_file(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        with open(path, "rb") as handle:
            for raw in handle:
                try:
                    records.append(json.loads(raw))
                except ValueError:
                    continue  # a torn final line from a crash mid-write
    except OSError:
        pass
    return records


def turns_from_records(
    records: Iterable[dict[str, Any]],
    *,
    include_incomplete: bool,
    skip: set[str] = frozenset(),  # type: ignore[assignment]
) -> list[tuple[dict[str, Any], list[dict[str, Any]], bool]]:
    """Group journal records into (turn, steps, complete) tuples."""
    complete: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    partial: dict[str, dict[str, Any]] = {}
    partial_steps: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        kind = record.get("kind")
        if kind == "turn" and isinstance(record.get("turn"), dict):
            turn = record["turn"]
            complete[turn["turn_id"]] = (turn, list(record.get("steps") or []))
        elif kind == "step" and isinstance(record.get("step"), dict):
            turn_id = record["step"].get("turn_id")
            if turn_id:
                partial.setdefault(turn_id, dict(record.get("turn_meta") or {}, turn_id=turn_id))
                partial_steps.setdefault(turn_id, {})[record["step"]["step_id"]] = record["step"]
    result = [(turn, steps, True) for turn_id, (turn, steps) in complete.items() if turn_id not in skip]
    if include_incomplete:
        for turn_id, meta in partial.items():
            if turn_id in complete or turn_id in skip:
                continue
            steps = sorted(partial_steps[turn_id].values(), key=lambda s: s.get("step_order") or 0)
            result.append((_interrupted_turn(meta, steps), steps, False))
    return result


def _interrupted_turn(meta: dict[str, Any], steps: list[dict[str, Any]]) -> dict[str, Any]:
    turn = {col: meta.get(col) for col in TURN_COLUMNS}
    cached = sum(int(s.get("cached_tokens") or 0) for s in steps)
    inputs = sum(int(s.get("input_tokens") or 0) for s in steps)
    thinking = sum(int(s.get("thinking_tokens") or 0) for s in steps)
    answer = sum(int(s.get("output_tokens") or 0) for s in steps)
    turn.update(
        status="interrupted",
        has_sql_repaired=int(any(s.get("step_name") == "repair_sql" for s in steps)),
        is_follow_up=0,
        total_latency_seconds=round(sum(float(s.get("latency_seconds") or 0) for s in steps), 4),
        total_tokens=inputs + thinking + answer,
        input_tokens_uncached=max(0, inputs - cached),
        input_tokens_cached=cached,
        output_tokens_thinking=thinking,
        output_tokens_answer=answer,
        total_cost_usd=sum(float(s.get("cost_usd") or 0) for s in steps),
        user_rating=None,
        created_at=meta.get("created_at") or (steps[0].get("created_at") if steps else datetime.now(UTC).isoformat()),
    )
    return turn


def recover_orphaned_journals(db_path: str, directory: str, *, own_id: str | None = None) -> int:
    """Replay and delete journals left by processes that have exited. Returns turns written."""
    root = Path(directory)
    if not root.is_dir():
        return 0
    written = 0
    for lock_path in sorted(root.glob("*.lock")):
        journal_id = lock_path.stem
        if journal_id == own_id:
            continue
        journal_path = root / f"{journal_id}{TelemetryJournal.SUFFIX}"
        try:
            handle = open(lock_path, "a+b")  # noqa: SIM115
        except OSError:
            continue
        try:
            if not _try_lock(handle):
                continue  # owner is alive
            records = read_journal_file(journal_path)
            turns = turns_from_records(records, include_incomplete=True)
            for turn, steps, is_complete in turns:
                write_turn(db_path, turn, steps, overwrite=is_complete)
                written += 1
            _unlock(handle)
            handle.close()
            handle = None
            for p in (journal_path, lock_path):
                try:
                    p.unlink()
                except OSError:
                    pass
            if turns:
                logger.info("Analytics: recovered %d turns from journal %s", len(turns), journal_id)
        except Exception:
            logger.exception("Analytics: journal recovery failed for %s; will retry", journal_id)
        finally:
            if handle is not None:
                _unlock(handle)
                handle.close()
    # A journal file whose lock file vanished (manual cleanup) is replayed too.
    for journal_path in root.glob(f"*{TelemetryJournal.SUFFIX}"):
        if journal_path.stem != own_id and not (root / f"{journal_path.stem}.lock").exists():
            try:
                for turn, steps, is_complete in turns_from_records(read_journal_file(journal_path), include_incomplete=True):
                    write_turn(db_path, turn, steps, overwrite=is_complete)
                    written += 1
                journal_path.unlink()
            except Exception:
                logger.exception("Analytics: replay of unlocked journal %s failed", journal_path.name)
    return written


# --------------------------------------------------------------------------- writer


class AnalyticsWriter:
    """Journals every record, then writes it to SQLite on one daemon thread.

    ``journal_step`` and ``submit`` never block on SQLite and never raise.
    """

    def __init__(
        self,
        db_path: str,
        max_queue: int = 1000,
        *,
        journal_dir: str | None = None,
        retention_days: int = 0,
        rotate_bytes: int = 1_000_000,
        recovery_interval_seconds: float = 60.0,
        idle_poll_seconds: float = 1.0,
    ) -> None:
        self.db_path = db_path
        self._queue: queue.Queue[tuple[dict[str, Any], list[dict[str, Any]]]] = queue.Queue(maxsize=max_queue)
        self._schema_ready = False
        self._retention_days = retention_days
        self._rotate_bytes = rotate_bytes
        self._recovery_interval = recovery_interval_seconds
        self._idle_poll = idle_poll_seconds
        self._needs_rescan = threading.Event()
        self._stop = threading.Event()
        self._in_flight: dict[str, float] = {}
        self._in_flight_lock = threading.Lock()
        self._last_recovery = 0.0
        self._last_purge = 0.0
        self._retry_delay = 0.0
        self.stats = {"written": 0, "write_failures": 0, "journal_failures": 0, "queue_full": 0, "recovered": 0}
        self.journal: TelemetryJournal | None = None
        if journal_dir:
            try:
                self.journal = TelemetryJournal(journal_dir)
            except Exception:
                logger.exception("Analytics journal unavailable in %s; falling back to memory-only queue", journal_dir)
        self._thread = threading.Thread(target=self._run, name="analytics-writer", daemon=True)
        self._thread.start()

    # -- producer side (chat threads) --------------------------------------

    def begin_turn(self, turn_id: str) -> None:
        with self._in_flight_lock:
            self._in_flight[turn_id] = time.monotonic()

    def journal_step(self, turn_meta: dict[str, Any], step_row: dict[str, Any]) -> None:
        if self.journal is None:
            return
        try:
            if not self.journal.append({"kind": "step", "turn_meta": turn_meta, "step": step_row}):
                self.stats["journal_failures"] += 1
        except Exception:
            self.stats["journal_failures"] += 1
            logger.exception("Analytics journal_step failed")

    def submit(self, turn: dict[str, Any], steps: list[dict[str, Any]]) -> bool:
        journaled = False
        try:
            if self.journal is not None:
                journaled = self.journal.append({"kind": "turn", "turn": turn, "steps": steps})
                if not journaled:
                    self.stats["journal_failures"] += 1
        except Exception:
            logger.exception("Analytics journal append failed")
        finally:
            with self._in_flight_lock:
                self._in_flight.pop(turn.get("turn_id"), None)
        try:
            self._queue.put_nowait((turn, steps))
            return True
        except queue.Full:
            self.stats["queue_full"] += 1
            if journaled:
                self._needs_rescan.set()
                logger.warning("Analytics queue full; turn_id=%s kept in journal for replay", turn.get("turn_id"))
                return True
            logger.error("Analytics queue full and journal unavailable; dropped turn_id=%s", turn.get("turn_id"))
            return False
        except Exception:
            logger.exception("Analytics submit failed")
            return False

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until queued records are written. Returns False on timeout."""
        done = threading.Event()

        def _wait() -> None:
            self._queue.join()
            done.set()

        threading.Thread(target=_wait, daemon=True).start()
        return done.wait(timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Write what is queued, then release the journal (deleted only if nothing is pending)."""
        flushed = self.flush(timeout)
        self._stop.set()
        if self.journal is not None:
            with self._in_flight_lock:
                idle = not self._in_flight
            clean = flushed and idle and not self._needs_rescan.is_set()
            self.journal.close(delete=clean)
            if not clean:
                logger.warning("Analytics: journal %s kept for replay by another process", self.journal.journal_id)

    def status(self) -> dict[str, Any]:
        return {
            "journal": str(self.journal.path) if self.journal else None,
            "queued": self._queue.qsize(),
            "pending_replay": self._needs_rescan.is_set(),
            **self.stats,
        }

    # -- writer thread -----------------------------------------------------

    def _ensure_schema(self) -> None:
        if not self._schema_ready:
            ensure_analytics_schema(self.db_path)
            self._schema_ready = True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                turn, steps = self._queue.get(timeout=self._idle_poll)
            except queue.Empty:
                self._idle_tasks()
                continue
            try:
                if self._retry_delay:
                    time.sleep(self._retry_delay)
                self._ensure_schema()
                write_turn(self.db_path, turn, steps)
                self.stats["written"] += 1
                self._retry_delay = 0.0
            except Exception:
                self.stats["write_failures"] += 1
                self._retry_delay = min(30.0, (self._retry_delay or 0.5) * 2)
                if self.journal is not None:
                    self._needs_rescan.set()
                logger.exception(
                    "Analytics write failed for turn_id=%s (%s); retry from journal in %.1fs",
                    turn.get("turn_id"),
                    "kept in journal" if self.journal is not None else "lost",
                    self._retry_delay,
                )
            finally:
                self._queue.task_done()

    def _idle_tasks(self) -> None:
        now = time.monotonic()
        try:
            if self._needs_rescan.is_set() and self.journal is not None and self._queue.empty():
                self._replay_own_journal()
            if self.journal is not None and now - self._last_recovery >= self._recovery_interval:
                self._last_recovery = now
                self._ensure_schema()
                self.stats["recovered"] += recover_orphaned_journals(
                    self.db_path, str(self.journal.directory), own_id=self.journal.journal_id
                )
            if self._retention_days > 0 and now - self._last_purge >= 24 * 3600:
                self._last_purge = now
                self._ensure_schema()
                deleted = purge_older_than(self.db_path, self._retention_days)
                if deleted:
                    logger.info("Analytics retention: deleted %d turns older than %d days", deleted, self._retention_days)
            self._maybe_rotate()
        except Exception:
            logger.exception("Analytics idle maintenance failed; will retry")

    def _replay_own_journal(self) -> None:
        assert self.journal is not None
        with self._in_flight_lock:
            running = set(self._in_flight)
        self._ensure_schema()
        turns = turns_from_records(self.journal.read(), include_incomplete=False, skip=running)
        for turn, steps, _ in turns:
            write_turn(self.db_path, turn, steps)
        self._needs_rescan.clear()
        self._retry_delay = 0.0
        if turns:
            logger.info("Analytics: replayed %d turns from own journal", len(turns))

    def _maybe_rotate(self) -> None:
        if self.journal is None or self.journal.size() < self._rotate_bytes:
            return
        if not self._queue.empty() or self._needs_rescan.is_set():
            return
        with self._in_flight_lock:
            # Ignore turns stuck for over an hour (a tracker that never finished).
            cutoff = time.monotonic() - 3600
            for turn_id in [t for t, started in self._in_flight.items() if started < cutoff]:
                self._in_flight.pop(turn_id, None)
            if self._in_flight:
                return
            self.journal.rotate()


_default_writer: AnalyticsWriter | None = None
_default_writer_lock = threading.Lock()


def default_journal_dir(db_path: str, configured: str | None) -> str:
    if configured:
        return configured
    return str(Path(db_path).resolve().parent / "analytics_journal")


def get_default_writer() -> AnalyticsWriter | None:
    """Process-wide writer for CHAT_HISTORY_DB, or None if it cannot be created."""
    global _default_writer
    if _default_writer is not None:
        return _default_writer
    with _default_writer_lock:
        if _default_writer is None:
            try:
                from ..config import settings

                _default_writer = AnalyticsWriter(
                    settings.chat_history_db,
                    journal_dir=default_journal_dir(settings.chat_history_db, settings.analytics_journal_dir),
                    retention_days=settings.analytics_retention_days,
                )
            except Exception:
                logger.exception("Analytics writer unavailable; telemetry disabled")
                return None
    return _default_writer


def close_default_writer(timeout: float = 5.0) -> None:
    global _default_writer
    with _default_writer_lock:
        writer, _default_writer = _default_writer, None
    if writer is not None:
        writer.close(timeout)
