"""Analytics tables: column lists, DDL, in-place migrations and the call-row backfill.

Three tables, all in the chat-history database:

- ``chatbot_turn_analytics``: one row per chat turn (question, status, totals).
- ``chatbot_step_analytics``: one row per pipeline step; the step's LLM calls are
  also kept as JSON in ``step_detail_json`` (the journal format).
- ``chatbot_llm_call_analytics``: one row per billed item, derived from that JSON
  on every write. Cost queries read this table. ``call_kind`` says what it is:
  ``llm`` (a chat request), ``profile_refresh`` (background profile summary),
  ``embedding`` (priced per character), ``cache_create`` (tokens written to a
  context cache) or ``cache_storage`` (cache token-hours). ``billed_units`` holds
  the characters or token-hours of the last two, priced at ``unit_price_per_million``.

``ensure_analytics_schema`` is idempotent and safe to run from several workers.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

from .db import connect, float_or_none, non_negative_int, transaction, utc_now_iso
from .pricing.registry import DEFAULT_SEED_FILE, apply_seed, create_registry_tables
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
    "call_kind",
    "billed_units",
    "unit_price_per_million",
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
        created_at TEXT NOT NULL,
        call_kind TEXT NOT NULL DEFAULT 'llm',
        billed_units REAL NOT NULL DEFAULT 0,
        unit_price_per_million REAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_turn ON chatbot_llm_call_analytics(turn_id, step_id, call_order)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_step ON chatbot_llm_call_analytics(step_id)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_billed ON chatbot_llm_call_analytics(billed_model, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_requested "
    "ON chatbot_llm_call_analytics(requested_model, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_unpriced "
    "ON chatbot_llm_call_analytics(billed_model) WHERE priced = 0",
)

# (column, type) pairs added after the initial schema. Fixed names only - never
# user input - so formatting them into ALTER TABLE is safe.
_ADDED_TURN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("generated_sql", "TEXT"),
    ("answer_text", "TEXT"),
)
_ADDED_STEP_COLUMNS: tuple[tuple[str, str], ...] = (("priced", "INTEGER NOT NULL DEFAULT 1"),)
_ADDED_CALL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("service_tier", "TEXT"),
    ("call_kind", "TEXT NOT NULL DEFAULT 'llm'"),
    ("billed_units", "REAL NOT NULL DEFAULT 0"),
    ("unit_price_per_million", "REAL"),
)
_POST_MIGRATION = (
    "CREATE INDEX IF NOT EXISTS idx_step_analytics_unpriced ON chatbot_step_analytics(priced) WHERE priced = 0",
    "CREATE INDEX IF NOT EXISTS idx_call_analytics_kind ON chatbot_llm_call_analytics(call_kind, created_at)",
)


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
    except Exception:
        return str(DEFAULT_SEED_FILE)
    return settings.pricing_seed_file or None


def ensure_analytics_schema(db_path: str, *, seed_file: str | Path | bool | None = True) -> None:
    """Create the analytics and price tables, migrate, backfill and seed. Idempotent.

    ``seed_file=True`` uses PRICING_SEED_FILE; ``None``/``False`` skips seeding.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    if seed_file is True:
        seed_file = _configured_seed_file()
    with closing(connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        with transaction(conn):
            had_calls_table = _table_exists(conn, "chatbot_llm_call_analytics")
            for statement in _SCHEMA:
                conn.execute(statement)
            create_registry_tables(conn)
            _migrate(conn, had_calls_table=had_calls_table)
            if not had_calls_table:
                backfilled = _backfill_calls(conn)
                if backfilled:
                    logger.info("Analytics: backfilled %d LLM call rows from step history", backfilled)
            if seed_file:
                apply_seed(conn, seed_file)


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    query = "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
    return conn.execute(query, (name,)).fetchone() is not None


def _migrate(conn: sqlite3.Connection, *, had_calls_table: bool) -> None:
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


def _backfill_calls(conn: sqlite3.Connection) -> int:
    """Create call rows for steps written before the call table existed."""
    columns = ("step_id", "turn_id", "step_name", "step_detail_json", "created_at")
    cursor = conn.execute(f"SELECT {', '.join(columns)} FROM chatbot_step_analytics WHERE step_detail_json IS NOT NULL")
    count = 0
    while rows := cursor.fetchmany(1000):
        batch = [call for row in rows for call in call_rows_for_step(dict(zip(columns, row, strict=True)))]
        if batch:
            conn.executemany(CALL_INSERT, batch)
            count += len(batch)
    return count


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
            "latency_seconds": float_or_none(call.get("latency_seconds")),
            "input_tokens_uncached": non_negative_int(call.get("input_tokens_uncached")),
            "input_tokens_cached": non_negative_int(call.get("input_tokens_cached")),
            "input_tokens_cache_write": non_negative_int(call.get("input_tokens_cache_write")),
            "output_tokens_thinking": non_negative_int(call.get("output_tokens_thinking")),
            "output_tokens_answer": non_negative_int(call.get("output_tokens_answer")),
            "cost_usd": float_or_none(call.get("cost_usd")) or 0.0,
            "input_cost_usd": float_or_none(call.get("input_cost_usd")) or 0.0,
            "cached_input_cost_usd": float_or_none(call.get("cached_input_cost_usd")) or 0.0,
            "cache_write_cost_usd": float_or_none(call.get("cache_write_cost_usd")) or 0.0,
            "output_cost_usd": float_or_none(call.get("output_cost_usd")) or 0.0,
            "priced": 1 if call.get("priced", True) else 0,
            "price_id": price.get("price_id"),
            "price_source": price.get("source"),
            "input_per_million": float_or_none(price.get("input_per_million")),
            "cached_input_per_million": float_or_none(price.get("cached_input_per_million")),
            "output_per_million": float_or_none(price.get("output_per_million")),
            "created_at": call.get("created_at") or step.get("created_at") or utc_now_iso(),
            "call_kind": call.get("kind") or "llm",
            "billed_units": float_or_none(call.get("billed_units")) or 0.0,
            "unit_price_per_million": float_or_none(price.get("unit_price_per_million")),
        }
        rows.append(tuple(record[c] for c in CALL_COLUMNS))
    return rows


CALL_INSERT = (
    f"INSERT OR REPLACE INTO chatbot_llm_call_analytics ({', '.join(CALL_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in CALL_COLUMNS)})"
)
