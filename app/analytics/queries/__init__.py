"""Read-only queries behind the usage dashboard, one module per tab.

- ``base``: shared filters, the filtered-turns CTE and small math helpers.
- ``overview``: Overview tab (KPIs, trends, breakdowns, top users).
- ``cost``: Cost & Tokens tab (from individual LLM calls).
- ``conversations``: Conversation Log tab and CSV exports.
- ``pricing``: price/registry status shown on the pricing endpoints.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .conversations import ConversationRepository
from .cost import CostRepository
from .overview import OverviewRepository
from .pricing import PricingRepository


@dataclass(frozen=True)
class AnalyticsQueries:
    """One repository per dashboard tab, sharing a single read-only connection."""

    utc_offset_minutes: int
    overview: OverviewRepository
    cost: CostRepository
    conversations: ConversationRepository
    pricing: PricingRepository

    @classmethod
    def on(cls, conn: sqlite3.Connection, utc_offset_minutes: int) -> AnalyticsQueries:
        return cls(
            utc_offset_minutes=utc_offset_minutes,
            overview=OverviewRepository(conn, utc_offset_minutes),
            cost=CostRepository(conn, utc_offset_minutes),
            conversations=ConversationRepository(conn, utc_offset_minutes),
            pricing=PricingRepository(conn, utc_offset_minutes),
        )
