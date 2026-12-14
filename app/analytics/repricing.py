"""Fill in cost for analytics steps recorded while no price was known.

A step is stored with ``priced = 0`` when at least one of its LLM calls had no
list price at call time (for example: the worker had just started and the
catalog fetch had not finished, or the catalog was unreachable). Each call's
token counts are kept in ``step_detail_json.llm_calls``, so once prices are
loaded the cost can be computed from them.

Rows are only ever moved from unpriced to priced. A row that is already priced
is never touched, so a later price change never rewrites history.
Running this from several workers at once is safe: each update re-checks
``priced = 0`` inside its own transaction.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any

from .pricing import TokenUsage, calculate_cost, has_prices

logger = logging.getLogger(__name__)

_BATCH = 500


def _reprice_detail(detail: dict[str, Any]) -> tuple[float, bool]:
    """Price every unpriced call in place. Returns (step cost, all calls priced)."""
    calls = detail.get("llm_calls") or []
    total = 0.0
    all_priced = True
    for call in calls:
        if not call.get("priced", True):
            usage = TokenUsage(
                input_uncached=int(call.get("input_tokens_uncached") or 0),
                input_cached=int(call.get("input_tokens_cached") or 0),
                output_thinking=int(call.get("output_tokens_thinking") or 0),
                output_answer=int(call.get("output_tokens_answer") or 0),
            )
            result = calculate_cost(call.get("model"), usage)
            if result.priced:
                call["cost_usd"] = result.cost_usd
                call["priced"] = True
                call["repriced"] = True
            else:
                all_priced = False
        total += float(call.get("cost_usd") or 0.0)
    detail["priced"] = all_priced
    return total, all_priced


def reprice_unpriced_steps(db_path: str) -> int:
    """Price every step that is still unpriced. Returns the number of steps fixed."""
    if not has_prices():
        return 0
    fixed = 0
    try:
        conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    except sqlite3.Error:
        logger.exception("Repricing: cannot open %s", db_path)
        return 0
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        last_id = ""
        while True:
            rows = conn.execute(
                "SELECT step_id, turn_id, step_detail_json FROM chatbot_step_analytics "
                "WHERE priced = 0 AND step_id > ? ORDER BY step_id LIMIT ?",
                (last_id, _BATCH),
            ).fetchall()
            if not rows:
                break
            last_id = rows[-1][0]
            updates: list[tuple[float, str, str]] = []
            turns: set[str] = set()
            for step_id, turn_id, raw in rows:
                try:
                    detail = json.loads(raw) if raw else {}
                except (TypeError, ValueError):
                    continue
                cost, all_priced = _reprice_detail(detail)
                if all_priced:
                    updates.append((cost, json.dumps(detail, ensure_ascii=True, default=str), step_id))
                    turns.add(turn_id)
            if not updates:
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                for cost, detail_json, step_id in updates:
                    cursor = conn.execute(
                        "UPDATE chatbot_step_analytics SET cost_usd = ?, step_detail_json = ?, priced = 1 "
                        "WHERE step_id = ? AND priced = 0",
                        (cost, detail_json, step_id),
                    )
                    fixed += cursor.rowcount
                conn.executemany(
                    "UPDATE chatbot_turn_analytics SET total_cost_usd = "
                    "(SELECT COALESCE(SUM(cost_usd), 0) FROM chatbot_step_analytics s "
                    " WHERE s.turn_id = chatbot_turn_analytics.turn_id) WHERE turn_id = ?",
                    [(t,) for t in turns],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc) or "no such column" in str(exc):
            return fixed  # schema not created yet; nothing to reprice
        logger.exception("Repricing failed after %d steps", fixed)
    except Exception:
        logger.exception("Repricing failed after %d steps", fixed)
    finally:
        conn.close()
    if fixed:
        logger.info("Repricing: priced %d steps recorded before prices were available", fixed)
    return fixed


def count_unpriced_steps(conn: sqlite3.Connection) -> int:
    try:
        return int(conn.execute("SELECT COUNT(*) FROM chatbot_step_analytics WHERE priced = 0").fetchone()[0])
    except sqlite3.Error:
        return 0
