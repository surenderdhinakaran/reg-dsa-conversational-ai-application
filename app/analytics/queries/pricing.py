"""Read-only pricing views for the dashboard: current rates, models waiting for a price, usage per model."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

from .. import schemas
from ..pricing import registry
from ..pricing.book import NON_STANDARD_TIERS, effective_price, price_to_dict
from ..store import STANDALONE_TURN_ID
from .base import Repository


def current_price(model: str | None, provider: str | None = None) -> schemas.PriceRates | None:
    """The base price in effect now for ``model`` on ``provider`` (manual > catalog > seed), or None."""
    key, price = effective_price(model, provider=provider)
    if price is None:
        return None
    data = price_to_dict(key or "", price)
    data.pop("model", None)
    data.pop("provider", None)
    return schemas.PriceRates(**data)


class PricingRepository(Repository):
    def unpriced_models(self) -> list[dict[str, Any]]:
        """Models with calls still waiting for a price, most calls first."""
        try:
            rows = self._conn.execute(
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
                "model": r[0],
                "provider": r[1],
                "calls": r[2],
                "tokens_in": r[3] or 0,
                "tokens_out": r[4] or 0,
                "first_seen": r[5],
                "last_seen": r[6],
            }
            for r in rows
        ]

    def count_unpriced_steps(self) -> int:
        try:
            return int(self._conn.execute("SELECT COUNT(*) FROM chatbot_step_analytics WHERE priced = 0").fetchone()[0])
        except sqlite3.Error:
            return 0

    def usage_by_model(self) -> dict[tuple[str, str], tuple[int, float, str | None]]:
        """(billed model, provider) -> (calls, cost, last used). Provider '' when unknown."""
        return {
            (r[0], r[1] or ""): (r[2], r[3] or 0.0, r[4])
            for r in self._conn.execute(
                "SELECT billed_model, provider, COUNT(*), SUM(cost_usd), MAX(created_at) "
                "FROM chatbot_llm_call_analytics GROUP BY billed_model, provider"
            )
        }

    def price_versions(self, model: str | None = None) -> list[dict[str, Any]]:
        return registry.list_prices(self._conn, model=model)

    def aliases(self) -> list[dict[str, Any]]:
        return registry.list_aliases(self._conn)

    def last_catalog_change(self) -> str | None:
        return registry.last_catalog_change(self._conn)

    def health(self, days: int = 30) -> dict[str, Any]:
        """Cost-completeness checks for /pricing/status (all workers, from the database)."""
        now = datetime.now(UTC)
        since = (now - timedelta(days=days)).isoformat()
        day_ago = (now - timedelta(days=1)).isoformat()
        tiers = tuple(sorted(NON_STANDARD_TIERS))
        try:
            failed = self._conn.execute(
                "SELECT COUNT(*) FROM chatbot_llm_call_analytics WHERE status != 'success' AND created_at >= ?",
                (day_ago,),
            ).fetchone()[0]
            non_standard = self._conn.execute(
                f"SELECT COUNT(*) FROM chatbot_llm_call_analytics WHERE created_at >= ? "
                f"AND service_tier IN ({', '.join('?' for _ in tiers)})",
                (since, *tiers),
            ).fetchone()[0]
            by_kind = {
                r[0]: {"calls": r[1], "cost_usd": round(r[2] or 0.0, 9)}
                for r in self._conn.execute(
                    "SELECT COALESCE(call_kind, 'llm'), COUNT(*), SUM(cost_usd) FROM chatbot_llm_call_analytics "
                    "WHERE created_at >= ? AND turn_id != ? GROUP BY 1 ORDER BY 1",
                    (since, STANDALONE_TURN_ID),
                )
            }
            cache_by_day = [
                {"day": r[0], "cost_usd": round(r[1] or 0.0, 9)}
                for r in self._conn.execute(
                    "SELECT substr(created_at, 1, 10) AS day, SUM(cost_usd) FROM chatbot_llm_call_analytics "
                    "WHERE created_at >= ? AND call_kind IN ('cache_create', 'cache_storage') "
                    "GROUP BY day ORDER BY day DESC LIMIT 14",
                    (since,),
                )
            ]
            standalone = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(cost_usd), 0) FROM chatbot_llm_call_analytics "
                "WHERE turn_id = ? AND created_at >= ?",
                (STANDALONE_TURN_ID, since),
            ).fetchone()
            standalone_by_step = {
                r[0]: {"calls": r[1], "cost_usd": round(r[2] or 0.0, 9)}
                for r in self._conn.execute(
                    "SELECT step_name, COUNT(*), COALESCE(SUM(cost_usd), 0) FROM chatbot_llm_call_analytics "
                    "WHERE turn_id = ? AND created_at >= ? GROUP BY step_name ORDER BY step_name",
                    (STANDALONE_TURN_ID, since),
                )
            }
        except sqlite3.Error:
            return {}
        return {
            "failed_calls_24h": int(failed or 0),
            "non_standard_tier_calls": int(non_standard or 0),
            "cost_by_kind": by_kind,
            "cache_cost_by_day": cache_by_day,
            "outside_totals": {
                "calls": int(standalone[0] or 0),
                "cost_usd": round(standalone[1] or 0.0, 9),
                "window_days": days,
                "by_step": standalone_by_step,
            },
        }

    def held_catalog_prices(self) -> list[dict[str, Any]]:
        return registry.held_catalog_prices(self._conn)

    def manual_prices_behind_catalog(self) -> list[dict[str, Any]]:
        return registry.manual_prices_behind_catalog(self._conn)
