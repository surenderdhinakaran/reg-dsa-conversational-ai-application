"""Overview tab: KPIs with last-period comparison, trends, breakdowns and top users.

Definitions are in ``base``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from .. import schemas
from .base import (
    HELPFUL,
    OK,
    RATED_FOR_SUCCESS,
    SESSION_KEY,
    UNKNOWN_LABEL,
    AnalyticsFilters,
    Repository,
    kpi_card,
    percent,
    ratio,
    rounded,
)

ACTIVE_WITHIN_DAYS = 7
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
# (slot, label, start hour inclusive, end hour exclusive); Night wraps midnight.
TIME_SLOTS: tuple[tuple[str, str, int, int], ...] = (
    ("AM", "04-07", 4, 7),
    ("Midday", "07-16", 7, 16),
    ("PM", "16-19", 16, 19),
    ("Night", "19-04", 19, 4),
)

TopUserSort = Literal["questions", "cost", "sessions", "last_active"]
_TOP_USER_ORDER: dict[str, str] = {sort: sort for sort in ("questions", "cost", "sessions", "last_active")}
_SHARE_COLUMNS = frozenset({"department", "subject_area"})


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


class OverviewRepository(Repository):
    # -- building blocks ---------------------------------------------------

    def period_totals(self, f: AnalyticsFilters) -> PeriodTotals:
        row = self._turns(
            f,
            f"""
            SELECT
                COUNT(*) AS questions,
                COUNT(DISTINCT user_id) AS users,
                COALESCE(SUM(cost), 0) AS cost,
                COALESCE(SUM({OK}), 0) AS ok,
                COALESCE(SUM({RATED_FOR_SUCCESS}), 0) AS rated_for_success,
                COUNT(DISTINCT {SESSION_KEY}) AS sessions,
                AVG(total_latency_seconds) AS avg_latency,
                COALESCE(SUM({HELPFUL}), 0) AS helpful,
                COUNT(user_rating) AS rated
            FROM f
            """,
        )[0]
        return PeriodTotals(**dict(row))

    def daily_totals(self, f: AnalyticsFilters) -> dict[date, DayTotals]:
        rows = self._turns(
            f,
            f"""
            SELECT
                date(local_ts) AS day,
                COUNT(*) AS questions,
                COUNT(DISTINCT user_id) AS users,
                COALESCE(SUM(cost), 0) AS cost,
                COALESCE(SUM({OK}), 0) AS ok,
                COALESCE(SUM({RATED_FOR_SUCCESS}), 0) AS rated_for_success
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
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT billed_model FROM chatbot_llm_call_analytics "
                "UNION SELECT DISTINCT model_name FROM chatbot_step_analytics"
            )
            if r[0]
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
            date_bounds=schemas.DateBounds(min_date=self.local_date(bounds[0]), max_date=self.local_date(bounds[1])),
            utc_offset_minutes=self.utc_offset_minutes,
        )

    def kpis(self, f: AnalyticsFilters) -> schemas.KpisResponse:
        cur = self.period_totals(f)
        lp = self.period_totals(f.previous())
        daily = self.daily_totals(f)
        days = f.date_range()

        def spark(getter: Callable[[DayTotals], float | None]) -> list[schemas.SparkPoint]:
            return [schemas.SparkPoint(date=d, value=rounded(getter(daily.get(d, DayTotals())))) for d in days]

        primary = [
            kpi_card(
                "questions_asked",
                "Questions Asked",
                "count",
                cur.questions,
                lp.questions,
                sparkline=spark(lambda d: d.questions),
            ),
            kpi_card("active_users", "Active Users", "count", cur.users, lp.users, sparkline=spark(lambda d: d.users)),
            kpi_card("total_llm_cost", "Total LLM Cost", "usd", cur.cost, lp.cost, sparkline=spark(lambda d: d.cost)),
            kpi_card(
                "success_rate",
                "Success Rate",
                "percent",
                cur.success_rate,
                lp.success_rate,
                rate=True,
                sparkline=spark(lambda d: d.success_rate),
            ),
        ]
        secondary = [
            kpi_card("sessions", "Sessions", "count", cur.sessions, lp.sessions),
            kpi_card(
                "questions_per_session",
                "Questions / Session",
                "ratio",
                ratio(cur.questions, cur.sessions),
                ratio(lp.questions, lp.sessions),
            ),
            kpi_card(
                "questions_per_active_user",
                "Questions / Active User",
                "ratio",
                ratio(cur.questions, cur.users),
                ratio(lp.questions, lp.users),
            ),
            kpi_card(
                "avg_cost_per_question",
                "Avg Cost / Question",
                "usd",
                ratio(cur.cost, cur.questions),
                ratio(lp.cost, lp.questions),
            ),
            kpi_card("avg_response_time", "Avg Response Time", "seconds", cur.avg_latency, lp.avg_latency),
            kpi_card("helpful_rating", "Helpful Rating", "percent", cur.helpful_rate, lp.helpful_rate, rate=True),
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
                    success_rate=rounded(day.success_rate, 4),
                )
            )

        slot_case = " ".join(
            f"WHEN hour >= {start} AND hour < {end} THEN '{slot}'" for slot, _, start, end in TIME_SLOTS if start < end
        )
        night = next(slot for slot, _, start, end in TIME_SLOTS if start > end)
        rows = self._turns(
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
                share_pct=rounded(percent(by_slot[slot]["questions"], total), 2) if slot in by_slot and total else 0.0,
            )
            for slot, label, _, _ in TIME_SLOTS
        ]
        return schemas.TrendsResponse(filters=f.applied(), daily=points, time_of_day=slots)

    def _share_rows(self, f: AnalyticsFilters, column: str) -> list[schemas.ShareRow]:
        if column not in _SHARE_COLUMNS:  # formatted into SQL below, so whitelist it
            raise ValueError(f"unsupported breakdown column: {column}")
        rows = self._turns(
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
            schemas.ShareRow(
                name=row["name"],
                questions=row["questions"],
                share_pct=rounded(percent(row["questions"], total), 2) or 0.0,
            )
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
                avg_questions=rounded(ratio(questions[i], day_count[i]), 4) or 0.0,
                avg_cost_usd=rounded(ratio(cost[i], day_count[i])) or 0.0,
            )
            for i in range(7)
        ]
        country_rows = self._turns(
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
        total_users = self._turns(f, "SELECT COUNT(DISTINCT user_id) AS users FROM f")[0]["users"]
        total_cost = self.period_totals(f).cost
        rows = self._turns(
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
                COALESCE(SUM({HELPFUL}), 0) AS helpful,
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
                    llm_cost_usd=rounded(row["cost"]) or 0.0,
                    share_of_cost_pct=rounded(percent(row["cost"], total_cost), 2),
                    helpful_pct=rounded(percent(row["helpful"], row["rated"]), 2),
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
