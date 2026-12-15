"""Read-only pricing views for the dashboard: current rates, models waiting for a price, usage per model."""

from __future__ import annotations

import sqlite3
from typing import Any

from .. import schemas
from ..pricing import registry
from ..pricing.book import effective_price, price_to_dict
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
