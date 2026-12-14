"""Fill in (or, on explicit request, recompute) the cost of recorded LLM calls.

A call is stored with ``priced = 0`` when the model that answered had no price
at call time: a new or rerouted model, a worker that started before prices
loaded, and so on. Its token counts are kept, so as soon as a price exists for
that model (seed, catalog or one added through the API) the cost is computed
with the price that was in effect *when the call was made*.

Default mode only moves calls from unpriced to priced; a priced call is never
touched, so routine price changes never rewrite history. ``force=True``
recomputes priced calls too and is meant for an admin correcting a wrong
price, always limited to a model and/or date range.

Each update re-checks its condition inside its own transaction, so running
this from several workers at once is safe. The step row, its ``llm_calls``
JSON and the turn total are kept in step with the call table.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any

from .pricing import TokenUsage, has_prices
from .tracker import PROVISIONED, cost_for_call

logger = logging.getLogger(__name__)

_BATCH = 500


def _usage(row: sqlite3.Row) -> TokenUsage:
    return TokenUsage(
        input_uncached=row["input_tokens_uncached"] or 0,
        input_cached=row["input_tokens_cached"] or 0,
        input_cache_write=row["input_tokens_cache_write"] or 0,
        output_thinking=row["output_tokens_thinking"] or 0,
        output_answer=row["output_tokens_answer"] or 0,
    )


def _patch_step(conn: sqlite3.Connection, step_id: str) -> str | None:
    """Recompute a step's cost/priced flag and JSON from its call rows. Returns its turn_id."""
    step = conn.execute(
        "SELECT turn_id, step_detail_json FROM chatbot_step_analytics WHERE step_id = ?", (step_id,)
    ).fetchone()
    if step is None:
        return None
    calls = {
        r["call_id"]: r
        for r in conn.execute("SELECT * FROM chatbot_llm_call_analytics WHERE step_id = ?", (step_id,))
    }
    by_order = {r["call_order"]: r for r in calls.values()}
    try:
        detail = json.loads(step["step_detail_json"]) if step["step_detail_json"] else {}
    except (TypeError, ValueError):
        detail = {}
    for index, call in enumerate(detail.get("llm_calls") or []):
        row = calls.get(call.get("call_id")) or by_order.get(index + 1)
        if row is None:
            continue
        was_priced = bool(call.get("priced", True))
        old_cost = float(call.get("cost_usd") or 0.0)
        call.update(
            cost_usd=row["cost_usd"],
            input_cost_usd=row["input_cost_usd"],
            cached_input_cost_usd=row["cached_input_cost_usd"],
            cache_write_cost_usd=row["cache_write_cost_usd"],
            output_cost_usd=row["output_cost_usd"],
            priced=bool(row["priced"]),
        )
        if row["price_id"] is not None or row["input_per_million"] is not None:
            call["price"] = {
                **(call.get("price") or {}),
                "price_id": row["price_id"],
                "source": row["price_source"],
                "input_per_million": row["input_per_million"],
                "cached_input_per_million": row["cached_input_per_million"],
                "output_per_million": row["output_per_million"],
            }
        if row["priced"] and (not was_priced or abs(old_cost - row["cost_usd"]) > 1e-15):
            call["repriced"] = True
    all_priced = all(r["priced"] for r in calls.values()) if calls else True
    total = sum(r["cost_usd"] for r in calls.values())
    if detail.get("llm_calls"):
        detail["priced"] = all_priced
    conn.execute(
        "UPDATE chatbot_step_analytics SET cost_usd = ?, priced = ?, step_detail_json = ? WHERE step_id = ?",
        (total, int(all_priced), json.dumps(detail, ensure_ascii=True, default=str) if detail else None, step_id),
    )
    return step["turn_id"]


def reprice_calls(
    db_path: str,
    *,
    model: str | None = None,
    start: str | None = None,
    end: str | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Price unpriced calls (or, with ``force``, recompute all matching calls).

    ``model`` matches the billed (answering) model; ``start``/``end`` are
    inclusive ISO timestamps on the call's ``created_at``.
    Returns ``{"calls": n, "steps": n, "turns": n}`` updated.
    """
    result = {"calls": 0, "steps": 0, "turns": 0}
    from . import pricing

    if not has_prices() and pricing._external_pricer is None:
        return result
    try:
        conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    except sqlite3.Error:
        logger.exception("Repricing: cannot open %s", db_path)
        return result
    conn.row_factory = sqlite3.Row
    where = ["status = 'success'", f"COALESCE(service_tier, '') != '{PROVISIONED}'"]
    params: dict[str, Any] = {}
    if not force:
        where.append("priced = 0")
    if model:
        where.append("billed_model = :model")
        params["model"] = model.strip()
    if start:
        where.append("created_at >= :start")
        params["start"] = start
    if end:
        where.append("created_at <= :end")
        params["end"] = end
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        last_id = ""
        while True:
            rows = conn.execute(
                f"SELECT * FROM chatbot_llm_call_analytics WHERE {' AND '.join(where)} AND call_id > :last "
                "ORDER BY call_id LIMIT :limit",
                {**params, "last": last_id, "limit": _BATCH},
            ).fetchall()
            if not rows:
                break
            last_id = rows[-1]["call_id"]
            updates = []
            for row in rows:
                cost = cost_for_call(
                    row["billed_model"], _usage(row), row["created_at"], row["provider"], row["service_tier"]
                )
                if not cost.priced:
                    continue
                snap = cost.price_snapshot() or {}
                if force and row["priced"] and row["price_source"] == snap.get("source") \
                        and abs((row["cost_usd"] or 0.0) - cost.cost_usd) < 1e-15:
                    continue  # unchanged
                updates.append((
                    cost.cost_usd, cost.input_cost_usd, cost.cached_input_cost_usd, cost.cache_write_cost_usd,
                    cost.output_cost_usd, snap.get("price_id"), snap.get("source"), snap.get("input_per_million"),
                    snap.get("cached_input_per_million"), snap.get("output_per_million"),
                    row["call_id"], row["priced"],
                ))
            if not updates:
                continue
            conn.execute("BEGIN IMMEDIATE")
            try:
                steps: set[str] = set()
                for values in updates:
                    cursor = conn.execute(
                        "UPDATE chatbot_llm_call_analytics SET cost_usd = ?, input_cost_usd = ?, cached_input_cost_usd = ?, "
                        "cache_write_cost_usd = ?, output_cost_usd = ?, priced = 1, price_id = ?, price_source = ?, "
                        "input_per_million = ?, cached_input_per_million = ?, output_per_million = ? "
                        "WHERE call_id = ? AND priced = ?",
                        values,
                    )
                    if cursor.rowcount:
                        result["calls"] += 1
                        step_id = conn.execute(
                            "SELECT step_id FROM chatbot_llm_call_analytics WHERE call_id = ?", (values[10],)
                        ).fetchone()[0]
                        steps.add(step_id)
                turns = {t for t in (_patch_step(conn, s) for s in steps) if t}
                conn.executemany(
                    "UPDATE chatbot_turn_analytics SET total_cost_usd = "
                    "(SELECT COALESCE(SUM(cost_usd), 0) FROM chatbot_step_analytics s "
                    " WHERE s.turn_id = chatbot_turn_analytics.turn_id) WHERE turn_id = ?",
                    [(t,) for t in turns],
                )
                conn.execute("COMMIT")
                result["steps"] += len(steps)
                result["turns"] += len(turns)
            except Exception:
                conn.execute("ROLLBACK")
                raise
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc) or "no such column" in str(exc):
            return result  # schema not created yet; nothing to reprice
        logger.exception("Repricing failed after %d calls", result["calls"])
    except Exception:
        logger.exception("Repricing failed after %d calls", result["calls"])
    finally:
        conn.close()
    if result["calls"]:
        logger.info("Repricing: priced %(calls)d calls in %(steps)d steps / %(turns)d turns", result)
    return result


def reprice_unpriced_calls(db_path: str) -> int:
    """Price every call still unpriced. Returns the number of calls fixed."""
    return reprice_calls(db_path)["calls"]


def reprice_unpriced_steps(db_path: str) -> int:
    """Backward-compatible name: price unpriced calls, return the number of steps fixed."""
    return reprice_calls(db_path)["steps"]


def count_unpriced_steps(conn: sqlite3.Connection) -> int:
    try:
        return int(conn.execute("SELECT COUNT(*) FROM chatbot_step_analytics WHERE priced = 0").fetchone()[0])
    except sqlite3.Error:
        return 0


def unpriced_models(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Models with calls still waiting for a price, most calls first."""
    try:
        rows = conn.execute(
            "SELECT billed_model, provider, COUNT(*) AS calls, "
            "SUM(input_tokens_uncached + input_tokens_cached + input_tokens_cache_write) AS tokens_in, "
            "SUM(output_tokens_thinking + output_tokens_answer) AS tokens_out, "
            "MIN(created_at) AS first_seen, MAX(created_at) AS last_seen "
            "FROM chatbot_llm_call_analytics WHERE priced = 0 AND status = 'success' "
            "GROUP BY billed_model, provider ORDER BY calls DESC"
        ).fetchall()
    except sqlite3.Error:
        return []
    return [
        {
            "model": r[0], "provider": r[1], "calls": r[2], "tokens_in": r[3] or 0, "tokens_out": r[4] or 0,
            "first_seen": r[5], "last_seen": r[6],
        }
        for r in rows
    ]
