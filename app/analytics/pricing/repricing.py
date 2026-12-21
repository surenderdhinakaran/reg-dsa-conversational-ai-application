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
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from ..db import connect, transaction
from .book import PROVISIONED, CostResult, TokenUsage, cost_for_call, has_prices

logger = logging.getLogger(__name__)

_BATCH = 500
_EPSILON = 1e-15

_UPDATE_CALL = (
    "UPDATE chatbot_llm_call_analytics SET cost_usd = ?, input_cost_usd = ?, cached_input_cost_usd = ?, "
    "cache_write_cost_usd = ?, output_cost_usd = ?, priced = 1, price_id = ?, price_source = ?, "
    "input_per_million = ?, cached_input_per_million = ?, output_per_million = ?, unit_price_per_million = ? "
    "WHERE call_id = ? AND priced = ?"
)
_UPDATE_TURN_TOTAL = (
    "UPDATE chatbot_turn_analytics SET total_cost_usd = "
    "(SELECT COALESCE(SUM(cost_usd), 0) FROM chatbot_step_analytics s "
    " WHERE s.turn_id = chatbot_turn_analytics.turn_id) WHERE turn_id = ?"
)


@dataclass(frozen=True)
class _CallUpdate:
    call_id: str
    step_id: str
    was_priced: int
    cost: CostResult

    def params(self) -> tuple[Any, ...]:
        snap = self.cost.price_snapshot() or {}
        c = self.cost
        return (
            c.cost_usd,
            c.input_cost_usd,
            c.cached_input_cost_usd,
            c.cache_write_cost_usd,
            c.output_cost_usd,
            snap.get("price_id"),
            snap.get("source"),
            snap.get("input_per_million"),
            snap.get("cached_input_per_million"),
            snap.get("output_per_million"),
            snap.get("unit_price_per_million"),
            self.call_id,
            self.was_priced,
        )


def _usage(row: sqlite3.Row) -> TokenUsage:
    return TokenUsage(
        input_uncached=row["input_tokens_uncached"] or 0,
        input_cached=row["input_tokens_cached"] or 0,
        input_cache_write=row["input_tokens_cache_write"] or 0,
        output_thinking=row["output_tokens_thinking"] or 0,
        output_answer=row["output_tokens_answer"] or 0,
    )


def patch_step_and_turn(
    conn: sqlite3.Connection, step_id: str, *, extra: dict[str, dict[str, Any]] | None = None
) -> None:
    """Roll changed call rows up into their step (row and JSON) and turn total."""
    turn_id = _patch_step(conn, step_id, extra=extra)
    if turn_id:
        conn.execute(_UPDATE_TURN_TOTAL, (turn_id,))


def _patch_step(
    conn: sqlite3.Connection, step_id: str, *, extra: dict[str, dict[str, Any]] | None = None
) -> str | None:
    """Recompute a step's cost/priced flag and JSON from its call rows. Returns its turn_id.

    ``extra`` maps call ids to further JSON fields to set on those calls.
    """
    step = conn.execute(
        "SELECT turn_id, step_detail_json FROM chatbot_step_analytics WHERE step_id = ?", (step_id,)
    ).fetchone()
    if step is None:
        return None
    calls = {
        r["call_id"]: r for r in conn.execute("SELECT * FROM chatbot_llm_call_analytics WHERE step_id = ?", (step_id,))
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
        if row["billed_units"]:
            call["billed_units"] = row["billed_units"]
        call.update((extra or {}).get(row["call_id"]) or {})
        if row["price_id"] is not None or row["input_per_million"] is not None:
            call["price"] = {
                **(call.get("price") or {}),
                "price_id": row["price_id"],
                "source": row["price_source"],
                "input_per_million": row["input_per_million"],
                "cached_input_per_million": row["cached_input_per_million"],
                "output_per_million": row["output_per_million"],
                **(
                    {"unit_price_per_million": row["unit_price_per_million"]}
                    if row["unit_price_per_million"] is not None
                    else {}
                ),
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
    zero_cost: bool = False,
) -> dict[str, int]:
    """Price unpriced calls (or, with ``force``, recompute all matching calls).

    ``zero_cost`` selects only calls stored as priced at $0 although they have
    tokens (left by an older version whose price lookup failed) and re-costs them.

    ``model`` matches the billed (answering) model; ``start``/``end`` are
    inclusive ISO timestamps on the call's ``created_at``.
    Returns ``{"calls": n, "steps": n, "turns": n}`` updated.
    """
    result = {"calls": 0, "steps": 0, "turns": 0}
    if not has_prices():
        return result
    where, params = _call_filter(model=model, start=start, end=end, force=force or zero_cost)
    if zero_cost:
        where += f" AND priced = 1 AND COALESCE(cost_usd, 0) = 0 AND {_HAS_TOKENS}"
        force = True
    try:
        conn = connect(db_path, rows=True)
    except sqlite3.Error:
        logger.exception("Repricing: cannot open %s", db_path)
        return result
    try:
        with closing(conn):
            for rows in _batches(conn, where, params):
                updates = [u for row in rows if (u := _repriced(row, force)) is not None]
                if updates:
                    _apply(conn, updates, result)
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc) or "no such column" in str(exc):
            return result  # schema not created yet; nothing to reprice
        logger.exception("Repricing failed after %d calls", result["calls"])
    except Exception:
        logger.exception("Repricing failed after %d calls", result["calls"])
    if result["calls"]:
        logger.info("Repricing: priced %(calls)d calls in %(steps)d steps / %(turns)d turns", result)
    return result


_HAS_TOKENS = (
    "(COALESCE(input_tokens_uncached, 0) + COALESCE(input_tokens_cached, 0) + COALESCE(input_tokens_cache_write, 0)"
    " + COALESCE(output_tokens_thinking, 0) + COALESCE(output_tokens_answer, 0) + COALESCE(billed_units, 0)) > 0"
)


def reprice_zero_cost_calls(db_path: str) -> int:
    """Re-cost calls stored as priced at $0 that have tokens. Returns calls updated."""
    return reprice_calls(db_path, zero_cost=True)["calls"]


def _call_filter(*, model: str | None, start: str | None, end: str | None, force: bool) -> tuple[str, dict[str, Any]]:
    clauses = ["status = 'success'", f"COALESCE(service_tier, '') != '{PROVISIONED}'"]
    params: dict[str, Any] = {}
    if not force:
        clauses.append("priced = 0")
    if model:
        clauses.append("billed_model = :model")
        params["model"] = model.strip()
    if start:
        clauses.append("created_at >= :start")
        params["start"] = start
    if end:
        clauses.append("created_at <= :end")
        params["end"] = end
    return " AND ".join(clauses), params


def _batches(conn: sqlite3.Connection, where: str, params: dict[str, Any]):
    """Matching call rows in call_id order, ``_BATCH`` at a time (keyset pagination)."""
    sql = f"SELECT * FROM chatbot_llm_call_analytics WHERE {where} AND call_id > :last ORDER BY call_id LIMIT :limit"
    last_id = ""
    while rows := conn.execute(sql, {**params, "last": last_id, "limit": _BATCH}).fetchall():
        last_id = rows[-1]["call_id"]
        yield rows


def _repriced(row: sqlite3.Row, force: bool) -> _CallUpdate | None:
    """The new cost of one call, or None when it still has no price or (forced) did not change."""
    cost = cost_for_call(
        row["billed_model"],
        _usage(row),
        row["created_at"],
        row["provider"],
        row["service_tier"],
        kind=row["call_kind"],
        units=row["billed_units"] or 0.0,
    )
    if not cost.priced:
        return None
    if force and row["priced"]:
        unchanged_source = row["price_source"] == (cost.price_snapshot() or {}).get("source")
        if unchanged_source and abs((row["cost_usd"] or 0.0) - cost.cost_usd) < _EPSILON:
            return None
    return _CallUpdate(call_id=row["call_id"], step_id=row["step_id"], was_priced=row["priced"], cost=cost)


def _apply(conn: sqlite3.Connection, updates: list[_CallUpdate], result: dict[str, int]) -> None:
    """Write new call costs, then roll them up into their steps and turns, in one transaction.

    The ``priced = ?`` guard re-checks each call inside the transaction, so a call
    another worker already repriced is skipped.
    """
    with transaction(conn):
        written = [u for u in updates if conn.execute(_UPDATE_CALL, u.params()).rowcount]
        calls = len(written)
        steps = {u.step_id for u in written}
        turns = {t for t in (_patch_step(conn, s) for s in steps) if t}
        conn.executemany(_UPDATE_TURN_TOTAL, [(t,) for t in turns])
    result["calls"] += calls
    result["steps"] += len(steps)
    result["turns"] += len(turns)


def reprice_unpriced_calls(db_path: str) -> int:
    """Price every call still unpriced. Returns the number of calls fixed."""
    return reprice_calls(db_path)["calls"]


def reprice_unpriced_steps(db_path: str) -> int:
    """Backward-compatible name: price unpriced calls, return the number of steps fixed."""
    return reprice_calls(db_path)["steps"]


def unpriced_models_now_resolvable(conn: sqlite3.Connection) -> list[str]:
    """Billed models of unpriced calls that the current price book can now price."""
    try:
        rows = conn.execute(
            "SELECT DISTINCT billed_model, provider, call_kind FROM chatbot_llm_call_analytics "
            "WHERE priced = 0 AND status = 'success'"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return list(
        dict.fromkeys(
            r[0]
            for r in rows
            if r[0] and cost_for_call(r[0], TokenUsage(input_uncached=1), None, r[1], None, kind=r[2], units=1.0).priced
        )
    )
