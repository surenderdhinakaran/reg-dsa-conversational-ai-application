"""Aggregation queries behind the usage-analytics Overview tab.

Every query starts from one filtered CTE (``f``) over chatbot_turn_analytics so
all endpoints apply the same date / department / country / model filters.
Values are bound as SQL parameters; only fixed, whitelisted SQL fragments are
ever formatted into the statement text.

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
  Calls live in ``chatbot_llm_call_analytics``, one row per LLM request.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal

from . import schemas

SUCCESS_STATUS = "success"
NOT_RATED_FOR_SUCCESS = "cancelled"
HELPFUL_MIN_RATING = 1
ACTIVE_WITHIN_DAYS = 7
UNKNOWN_LABEL = "Unknown"
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
# (slot, label, start hour inclusive, end hour exclusive); Night wraps midnight.
TIME_SLOTS: tuple[tuple[str, str, int, int], ...] = (
    ("AM", "04-07", 4, 7),
    ("Midday", "07-16", 7, 16),
    ("PM", "16-19", 16, 19),
    ("Night", "19-04", 19, 4),
)

TopUserSort = Literal["questions", "cost", "sessions", "last_active"]
_TOP_USER_ORDER: dict[str, str] = {
    "questions": "questions",
    "cost": "cost",
    "sessions": "sessions",
    "last_active": "last_active",
}


_SHARE_COLUMNS = frozenset({"department", "subject_area"})


def clean_filter_value(value: str | None) -> str | None:
    """Treat empty strings and 'All' as no filter."""
    text = (value or "").strip()
    if not text or text.lower() == "all":
        return None
    return text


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


# --------------------------------------------------------------------------- math helpers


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


def _round(value: float | None, digits: int = 10) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(value, digits)


# --------------------------------------------------------------------------- SQL

# Calls of the turn matching the model / provider filters. The model filter
# matches the billed model (the one that answered and was charged).
_MODEL_CALLS = (
    "FROM chatbot_llm_call_analytics c "
    "WHERE c.turn_id = t.turn_id "
    "AND (:model IS NULL OR c.billed_model = :model) "
    "AND (:provider IS NULL OR c.provider = :provider)"
)


def _base_cte(f: AnalyticsFilters) -> tuple[str, dict[str, Any]]:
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


_OK = "CASE WHEN status = :success THEN 1 ELSE 0 END"
_RATED_FOR_SUCCESS = "CASE WHEN status != :not_rated THEN 1 ELSE 0 END"
_HELPFUL = "CASE WHEN user_rating >= :helpful THEN 1 ELSE 0 END"
_SESSION_KEY = "COALESCE(user_id, '') || '|' || COALESCE(session_id, '')"


@dataclass(frozen=True)
class PeriodTotals:
    questions: int
    users: int
    cost: float
    ok: int
    rated_for_success: int
    sessions: int
    avg_latency: float | None
    helpful: int
    rated: int

    @property
    def success_rate(self) -> float | None:
        return percent(self.ok, self.rated_for_success)

    @property
    def helpful_rate(self) -> float | None:
        return percent(self.helpful, self.rated)


@dataclass(frozen=True)
class DayTotals:
    questions: int = 0
    users: int = 0
    cost: float = 0.0
    ok: int = 0
    rated_for_success: int = 0

    @property
    def success_rate(self) -> float | None:
        return percent(self.ok, self.rated_for_success)


class AnalyticsRepository:
    def __init__(self, conn: sqlite3.Connection, utc_offset_minutes: int = 0) -> None:
        self._conn = conn
        self._conn.row_factory = sqlite3.Row
        self.utc_offset_minutes = utc_offset_minutes

    def _query(self, f: AnalyticsFilters, select_sql: str, extra: dict[str, Any] | None = None) -> list[sqlite3.Row]:
        cte, params = _base_cte(f)
        if extra:
            params.update(extra)
        return self._conn.execute(cte + select_sql, params).fetchall()

    def _local_date(self, stored: str | None) -> date | None:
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
        return (datetime.now(UTC) + timedelta(minutes=self.utc_offset_minutes)).date()

    # -- building blocks ---------------------------------------------------

    def period_totals(self, f: AnalyticsFilters) -> PeriodTotals:
        row = self._query(
            f,
            f"""
            SELECT
                COUNT(*) AS questions,
                COUNT(DISTINCT user_id) AS users,
                COALESCE(SUM(cost), 0) AS cost,
                COALESCE(SUM({_OK}), 0) AS ok,
                COALESCE(SUM({_RATED_FOR_SUCCESS}), 0) AS rated_for_success,
                COUNT(DISTINCT {_SESSION_KEY}) AS sessions,
                AVG(total_latency_seconds) AS avg_latency,
                COALESCE(SUM({_HELPFUL}), 0) AS helpful,
                COUNT(user_rating) AS rated
            FROM f
            """,
        )[0]
        return PeriodTotals(**dict(row))

    def daily_totals(self, f: AnalyticsFilters) -> dict[date, DayTotals]:
        rows = self._query(
            f,
            f"""
            SELECT
                date(local_ts) AS day,
                COUNT(*) AS questions,
                COUNT(DISTINCT user_id) AS users,
                COALESCE(SUM(cost), 0) AS cost,
                COALESCE(SUM({_OK}), 0) AS ok,
                COALESCE(SUM({_RATED_FOR_SUCCESS}), 0) AS rated_for_success
            FROM f
            GROUP BY day
            """,
        )
        result: dict[date, DayTotals] = {}
        for row in rows:
            result[date.fromisoformat(row["day"])] = DayTotals(
                questions=row["questions"],
                users=row["users"],
                cost=row["cost"],
                ok=row["ok"],
                rated_for_success=row["rated_for_success"],
            )
        return result

    # -- endpoints ---------------------------------------------------------

    def filter_options(self) -> schemas.FiltersResponse:
        departments = [
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT department FROM chatbot_turn_analytics "
                "WHERE department IS NOT NULL AND department != '' ORDER BY department"
            )
        ]
        countries = [
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT work_country FROM chatbot_turn_analytics "
                "WHERE work_country IS NOT NULL AND work_country != '' ORDER BY work_country"
            )
        ]
        seen_models = {
            r[0] for r in self._conn.execute("SELECT DISTINCT billed_model FROM chatbot_llm_call_analytics") if r[0]
        }
        providers = sorted(
            r[0] for r in self._conn.execute("SELECT DISTINCT provider FROM chatbot_llm_call_analytics") if r[0]
        )
        bounds = self._conn.execute("SELECT MIN(created_at), MAX(created_at) FROM chatbot_turn_analytics").fetchone()
        return schemas.FiltersResponse(
            departments=departments,
            countries=countries,
            models=["All", *sorted(seen_models)],
            providers=["All", *providers],
            date_bounds=schemas.DateBounds(min_date=self._local_date(bounds[0]), max_date=self._local_date(bounds[1])),
            utc_offset_minutes=self.utc_offset_minutes,
        )

    def kpis(self, f: AnalyticsFilters) -> schemas.KpisResponse:
        cur = self.period_totals(f)
        lp = self.period_totals(f.previous())
        daily = self.daily_totals(f)
        days = f.date_range()

        def spark(getter) -> list[schemas.SparkPoint]:
            return [schemas.SparkPoint(date=d, value=_round(getter(daily.get(d, DayTotals())))) for d in days]

        def card(key, label, unit, value, lp_value, *, rate=False, sparkline=None) -> schemas.KpiCard:
            return schemas.KpiCard(
                key=key,
                label=label,
                unit=unit,
                value=_round(value),
                lp_value=_round(lp_value),
                variance_pct=None if rate else _round(variance_pct(value, lp_value), 2),
                variance_pts=_round(variance_pts(value, lp_value), 2) if rate else None,
                sparkline=sparkline,
            )

        primary = [
            card("questions_asked", "Questions Asked", "count", cur.questions, lp.questions,
                 sparkline=spark(lambda d: d.questions)),
            card("active_users", "Active Users", "count", cur.users, lp.users,
                 sparkline=spark(lambda d: d.users)),
            card("total_llm_cost", "Total LLM Cost", "usd", cur.cost, lp.cost,
                 sparkline=spark(lambda d: d.cost)),
            card("success_rate", "Success Rate", "percent", cur.success_rate, lp.success_rate, rate=True,
                 sparkline=spark(lambda d: d.success_rate)),
        ]
        secondary = [
            card("sessions", "Sessions", "count", cur.sessions, lp.sessions),
            card("questions_per_session", "Questions / Session", "ratio",
                 ratio(cur.questions, cur.sessions), ratio(lp.questions, lp.sessions)),
            card("questions_per_active_user", "Questions / Active User", "ratio",
                 ratio(cur.questions, cur.users), ratio(lp.questions, lp.users)),
            card("avg_cost_per_question", "Avg Cost / Question", "usd",
                 ratio(cur.cost, cur.questions), ratio(lp.cost, lp.questions)),
            card("avg_response_time", "Avg Response Time", "seconds", cur.avg_latency, lp.avg_latency),
            card("helpful_rating", "Helpful Rating", "percent", cur.helpful_rate, lp.helpful_rate, rate=True),
        ]
        return schemas.KpisResponse(filters=f.applied(), primary=primary, secondary=secondary)

    def trends(self, f: AnalyticsFilters) -> schemas.TrendsResponse:
        daily = self.daily_totals(f)
        points = []
        for d in f.date_range():
            day = daily.get(d, DayTotals())
            points.append(
                schemas.DailyTrendPoint(
                    date=d,
                    total_questions=day.questions,
                    unique_users=day.users,
                    success_rate=_round(day.success_rate, 4),
                )
            )

        slot_case = " ".join(
            f"WHEN hour >= {start} AND hour < {end} THEN '{slot}'"
            for slot, _, start, end in TIME_SLOTS
            if start < end
        )
        night = next(slot for slot, _, start, end in TIME_SLOTS if start > end)
        rows = self._query(
            f,
            f"""
            SELECT slot, COUNT(*) AS questions, COUNT(DISTINCT user_id) AS users
            FROM (
                SELECT user_id, CASE {slot_case} ELSE '{night}' END AS slot
                FROM (SELECT user_id, CAST(strftime('%H', local_ts) AS INTEGER) AS hour FROM f)
            )
            GROUP BY slot
            """,
        )
        by_slot = {row["slot"]: row for row in rows}
        total = sum(row["questions"] for row in rows)
        slots = [
            schemas.TimeOfDaySlot(
                slot=slot,
                hours=label,
                questions=by_slot[slot]["questions"] if slot in by_slot else 0,
                unique_users=by_slot[slot]["users"] if slot in by_slot else 0,
                share_pct=_round(percent(by_slot[slot]["questions"], total), 2) if slot in by_slot and total else 0.0,
            )
            for slot, label, _, _ in TIME_SLOTS
        ]
        return schemas.TrendsResponse(filters=f.applied(), daily=points, time_of_day=slots)

    def _share_rows(self, f: AnalyticsFilters, column: str) -> list[schemas.ShareRow]:
        if column not in _SHARE_COLUMNS:  # formatted into SQL below, so whitelist it
            raise ValueError(f"unsupported breakdown column: {column}")
        rows = self._query(
            f,
            f"""
            SELECT COALESCE(NULLIF({column}, ''), :unknown) AS name, COUNT(*) AS questions
            FROM f
            GROUP BY name
            ORDER BY questions DESC, name ASC
            """,
            {"unknown": UNKNOWN_LABEL},
        )
        total = sum(row["questions"] for row in rows)
        return [
            schemas.ShareRow(name=row["name"], questions=row["questions"], share_pct=_round(percent(row["questions"], total), 2) or 0.0)
            for row in rows
        ]

    def breakdowns(self, f: AnalyticsFilters) -> schemas.BreakdownsResponse:
        daily = self.daily_totals(f)
        day_count = [0] * 7
        questions = [0] * 7
        cost = [0.0] * 7
        for d in f.date_range():
            weekday = d.weekday()
            day_count[weekday] += 1
            totals = daily.get(d)
            if totals:
                questions[weekday] += totals.questions
                cost[weekday] += totals.cost
        by_dow = [
            schemas.DayOfWeekRow(
                day=WEEKDAYS[i],
                days_in_period=day_count[i],
                avg_questions=_round(ratio(questions[i], day_count[i]), 4) or 0.0,
                avg_cost_usd=_round(ratio(cost[i], day_count[i])) or 0.0,
            )
            for i in range(7)
        ]
        country_rows = self._query(
            f,
            """
            SELECT COALESCE(NULLIF(work_country, ''), :unknown) AS country,
                   COUNT(*) AS total_questions,
                   COUNT(DISTINCT user_id) AS unique_users
            FROM f
            GROUP BY country
            ORDER BY total_questions DESC, country ASC
            """,
            {"unknown": UNKNOWN_LABEL},
        )
        return schemas.BreakdownsResponse(
            filters=f.applied(),
            by_department=self._share_rows(f, "department"),
            by_subject_area=self._share_rows(f, "subject_area"),
            by_day_of_week=by_dow,
            by_country=[schemas.CountryRow(**dict(row)) for row in country_rows],
        )

    def top_users(
        self,
        f: AnalyticsFilters,
        *,
        page: int = 1,
        page_size: int = 20,
        sort_by: TopUserSort = "questions",
    ) -> schemas.TopUsersResponse:
        order = _TOP_USER_ORDER[sort_by]  # whitelisted column name
        total_users = self._query(f, "SELECT COUNT(DISTINCT user_id) AS users FROM f")[0]["users"]
        total_cost = self.period_totals(f).cost
        rows = self._query(
            f,
            f"""
            SELECT
                user_id,
                MAX(user_name) AS name,
                MAX(department) AS department,
                MAX(work_country) AS country,
                COUNT(*) AS questions,
                COUNT(DISTINCT session_id) AS sessions,
                COALESCE(SUM(cost), 0) AS cost,
                COALESCE(SUM({_HELPFUL}), 0) AS helpful,
                COUNT(user_rating) AS rated,
                MAX(local_ts) AS last_active
            FROM f
            WHERE user_id IS NOT NULL
            GROUP BY user_id
            ORDER BY {order} DESC, user_id ASC
            LIMIT :limit OFFSET :skip
            """,
            {"limit": page_size, "skip": (page - 1) * page_size},
        )
        active_since = f.end_date - timedelta(days=ACTIVE_WITHIN_DAYS - 1)
        result_rows = []
        for row in rows:
            last_active = row["last_active"]
            last_day = date.fromisoformat(last_active[:10]) if last_active else None
            result_rows.append(
                schemas.TopUserRow(
                    user_id=row["user_id"],
                    name=row["name"],
                    department=row["department"],
                    country=row["country"],
                    questions=row["questions"],
                    sessions=row["sessions"],
                    llm_cost_usd=_round(row["cost"]) or 0.0,
                    share_of_cost_pct=_round(percent(row["cost"], total_cost), 2),
                    helpful_pct=_round(percent(row["helpful"], row["rated"]), 2),
                    last_active=last_active,
                    status="Active" if last_day and last_day >= active_since else "Inactive",
                )
            )
        return schemas.TopUsersResponse(
            filters=f.applied(),
            page=page,
            page_size=page_size,
            total_users=total_users,
            total_pages=math.ceil(total_users / page_size) if total_users else 0,
            sort_by=sort_by,
            rows=result_rows,
        )
