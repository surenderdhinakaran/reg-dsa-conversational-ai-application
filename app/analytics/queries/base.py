"""Shared building blocks for the dashboard queries.

Every query starts from one filtered CTE (``f``) over chatbot_turn_analytics, so
all endpoints apply the same date / department / country / model filters. Cost
and token queries add a ``calls`` CTE over chatbot_llm_call_analytics joined to
``f``. Values are bound as SQL parameters; only fixed, whitelisted SQL fragments
are ever formatted into the statement text.

Definitions used throughout:
- Dates are local dates at a fixed UTC offset (ANALYTICS_UTC_OFFSET_MINUTES).
  Date filters are inclusive on both ends.
- Last period (LP) is the window of the same length ending the day before
  ``start_date``.
- Success rate = turns with status 'success' / turns that were not cancelled.
- Helpful rating = turns rated >= HELPFUL_MIN_RATING / turns with any rating.
- A session is a (user, session_id) pair: clients that omit session_id all send
  "default", so session_id alone would merge different users.
- With a model (or provider) filter, a turn is included if any of its LLM calls
  was billed to that model (answered by it), and cost counts only those calls.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from .. import schemas

SUCCESS_STATUS = "success"
NOT_RATED_FOR_SUCCESS = "cancelled"
HELPFUL_MIN_RATING = 1
UNKNOWN_LABEL = "Unknown"
SQL_REPAIRED_BADGE = "SQL repaired"

STEP_LABELS: dict[str, str] = {
    "classify_intent": "Intent detection",
    "resolve_hierarchy_filters": "Filter resolution",
    "retrieve_context": "Context retrieval",
    "generate_sql": "SQL generation",
    "repair_sql": "SQL repair",
    "validate_sql": "SQL validation",
    "recommendation_fallback_sql": "Recommendation fallback SQL",
    "execute_sql": "Warehouse query",
    "format_results": "Result formatting",
    "generate_answer": "Answer generation",
    "forecast": "Forecast",
    "generate_forecast_answer": "Forecast answer",
    "suggest_followups": "Follow-up suggestions",
    "chart": "Chart selection",
    "non_data": "General reply",
    "restricted": "Restricted reply",
    "clarify": "Clarification",
    "error": "Error reply",
    "store_history": "History storage",
    "follow_up_answer": "Follow-up answer",
    "refine": "Refine request",
}


def step_label(step_name: str) -> str:
    return STEP_LABELS.get(step_name, step_name.replace("_", " ").capitalize())


def clean_filter_value(value: str | None) -> str | None:
    """Treat empty strings and 'All' as no filter."""
    text = (value or "").strip()
    if not text or text.lower() == "all":
        return None
    return text


def local_today(utc_offset_minutes: int) -> date:
    return (datetime.now(UTC) + timedelta(minutes=utc_offset_minutes)).date()


@dataclass(frozen=True)
class AnalyticsFilters:
    start_date: date
    end_date: date
    department: str | None = None
    work_country: str | None = None
    model: str | None = None
    utc_offset_minutes: int = 0
    provider: str | None = None

    @property
    def days(self) -> int:
        return (self.end_date - self.start_date).days + 1

    def previous(self) -> AnalyticsFilters:
        end = self.start_date - timedelta(days=1)
        return replace(self, start_date=end - timedelta(days=self.days - 1), end_date=end)

    def utc_bounds(self) -> tuple[str, str]:
        """[start, end) in UTC, formatted to compare with stored ISO timestamps."""
        offset = timedelta(minutes=self.utc_offset_minutes)
        start = datetime.combine(self.start_date, time.min) - offset
        end = datetime.combine(self.end_date + timedelta(days=1), time.min) - offset
        return start.strftime("%Y-%m-%dT%H:%M:%S"), end.strftime("%Y-%m-%dT%H:%M:%S")

    def date_range(self) -> list[date]:
        return [self.start_date + timedelta(days=i) for i in range(self.days)]

    def applied(self) -> schemas.AppliedFilters:
        lp = self.previous()
        return schemas.AppliedFilters(
            start_date=self.start_date,
            end_date=self.end_date,
            lp_start_date=lp.start_date,
            lp_end_date=lp.end_date,
            department=self.department,
            work_country=self.work_country,
            model=self.model,
            provider=self.provider,
        )


# --------------------------------------------------------------------------- math


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return numerator / denominator


def percent(numerator: float | None, denominator: float | None) -> float | None:
    value = ratio(numerator, denominator)
    return None if value is None else value * 100.0


def variance_pct(current: float | None, previous: float | None) -> float | None:
    """Relative change vs last period in %. None when there is nothing to compare to."""
    if current is None or previous is None or previous == 0:
        return None
    return (current - previous) / abs(previous) * 100.0


def variance_pts(current: float | None, previous: float | None) -> float | None:
    """Difference in percentage points, for metrics that are already rates."""
    if current is None or previous is None:
        return None
    return current - previous


def rounded(value: float | None, digits: int = 10) -> float | None:
    """Round for JSON output; NaN becomes None."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(value, digits)


def kpi_card(
    key: str,
    label: str,
    unit: str,
    value: float | None,
    lp_value: float | None,
    *,
    rate: bool = False,
    sparkline: list[schemas.SparkPoint] | None = None,
    details: dict[str, float | None] | None = None,
) -> schemas.KpiCard:
    """A KPI with its last-period value. Rates compare in points, everything else in %."""
    return schemas.KpiCard(
        key=key,
        label=label,
        unit=unit,
        value=rounded(value),
        lp_value=rounded(lp_value),
        variance_pct=None if rate else rounded(variance_pct(value, lp_value), 2),
        variance_pts=rounded(variance_pts(value, lp_value), 2) if rate else None,
        sparkline=sparkline,
        details={k: rounded(v, 4) for k, v in details.items()} if details else None,
    )


def requested_models(group_concat: str | None) -> list[str]:
    """Split a ``group_concat(DISTINCT requested_model)`` value."""
    return sorted(set((group_concat or "").split(",")) - {""})


# --------------------------------------------------------------------------- SQL

# Calls of the turn matching the model / provider filters. The model filter
# matches the billed model (the one that answered and was charged).
_MODEL_CALLS = (
    "FROM chatbot_llm_call_analytics c "
    "WHERE c.turn_id = t.turn_id "
    "AND (:model IS NULL OR c.billed_model = :model) "
    "AND (:provider IS NULL OR c.provider = :provider)"
)

_CALLS_CTE = """
    , calls AS (
        SELECT
            f.turn_id,
            f.local_ts,
            f.department,
            COALESCE(c.step_name, '') AS step_name,
            c.billed_model AS model,
            COALESCE(c.requested_model, c.billed_model) AS requested_model,
            COALESCE(c.provider, 'unknown') AS provider,
            c.rerouted,
            c.created_at,
            c.input_tokens_uncached + c.input_tokens_cache_write AS in_uncached,
            c.input_tokens_cached AS in_cached,
            c.output_tokens_thinking AS out_thinking,
            c.output_tokens_answer AS out_answer,
            c.cost_usd AS cost,
            c.priced,
            c.status,
            COALESCE(c.call_kind, 'llm') AS kind
        FROM f
        JOIN chatbot_llm_call_analytics c ON c.turn_id = f.turn_id
        WHERE (:model IS NULL OR c.billed_model = :model)
          AND (:provider IS NULL OR c.provider = :provider)
    )
"""

# Fragments over ``f``.
OK = "CASE WHEN status = :success THEN 1 ELSE 0 END"
RATED_FOR_SUCCESS = "CASE WHEN status != :not_rated THEN 1 ELSE 0 END"
HELPFUL = "CASE WHEN user_rating >= :helpful THEN 1 ELSE 0 END"
SESSION_KEY = "COALESCE(user_id, '') || '|' || COALESCE(session_id, '')"

# Fragments over ``calls``.
TOKENS = "in_uncached + in_cached + out_thinking + out_answer"
FAILED = "CASE WHEN status != 'success' THEN 1 ELSE 0 END"
SUCCEEDED = "CASE WHEN status = 'success' THEN 1 ELSE 0 END"
UNPRICED = "CASE WHEN status = 'success' AND priced = 0 THEN 1 ELSE 0 END"
# Requests made to the provider. Cache storage rows are a billed duration, not a
# request, so they add cost but are not counted as calls.
REQUEST = "CASE WHEN kind != 'cache_storage' THEN 1 ELSE 0 END"


def filtered_turns_cte(f: AnalyticsFilters) -> tuple[str, dict[str, Any]]:
    """``WITH f AS (...)``: the turns matching ``f``, with local time and (filtered) cost."""
    start, end = f.utc_bounds()
    params: dict[str, Any] = {
        "start": start,
        "end": end,
        "tz_offset": f"{f.utc_offset_minutes:+d} minutes",
        "department": f.department,
        "country": f.work_country,
        "model": f.model,
        "provider": f.provider,
        "helpful": HELPFUL_MIN_RATING,
        "success": SUCCESS_STATUS,
        "not_rated": NOT_RATED_FOR_SUCCESS,
    }
    call_filtered = bool(f.model or f.provider)
    cost = f"(SELECT COALESCE(SUM(c.cost_usd), 0) {_MODEL_CALLS})" if call_filtered else "t.total_cost_usd"
    model_where = f"AND EXISTS (SELECT 1 {_MODEL_CALLS})" if call_filtered else ""
    sql = f"""
    WITH f AS (
        SELECT
            t.turn_id,
            t.session_id,
            t.user_id,
            t.user_name,
            t.department,
            t.work_country,
            t.subject_area,
            t.status,
            t.total_latency_seconds,
            t.user_rating,
            t.user_email,
            t.question_text,
            t.has_sql_repaired,
            t.is_follow_up,
            t.total_tokens,
            datetime(t.created_at, :tz_offset) AS local_ts,
            {cost} AS cost
        FROM chatbot_turn_analytics t
        WHERE t.created_at >= :start AND t.created_at < :end
          AND (:department IS NULL OR t.department = :department)
          AND (:country IS NULL OR t.work_country = :country)
          {model_where}
    )
    """
    return sql, params


class Repository:
    """A read-only view over the analytics tables on one connection."""

    def __init__(self, conn: sqlite3.Connection, utc_offset_minutes: int = 0) -> None:
        conn.row_factory = sqlite3.Row
        self._conn = conn
        self.utc_offset_minutes = utc_offset_minutes

    def _turns(self, f: AnalyticsFilters, select_sql: str, extra: dict[str, Any] | None = None) -> list[sqlite3.Row]:
        """Run ``select_sql`` over the filtered turns CTE ``f``."""
        cte, params = filtered_turns_cte(f)
        return self._conn.execute(cte + select_sql, {**params, **(extra or {})}).fetchall()

    def _calls(self, f: AnalyticsFilters, select_sql: str, extra: dict[str, Any] | None = None) -> list[sqlite3.Row]:
        """Run ``select_sql`` over ``calls``: the LLM calls of the filtered turns."""
        cte, params = filtered_turns_cte(f)
        return self._conn.execute(cte + _CALLS_CTE + select_sql, {**params, **(extra or {})}).fetchall()

    def local_date(self, stored: str | None) -> date | None:
        if not stored:
            return None
        try:
            moment = datetime.fromisoformat(stored)
        except ValueError:
            return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=UTC)
        return (moment.astimezone(UTC) + timedelta(minutes=self.utc_offset_minutes)).date()

    def local_today(self) -> date:
        return local_today(self.utc_offset_minutes)
