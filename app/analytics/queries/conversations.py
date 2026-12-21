"""Conversation Log tab: paginated turn list, single-turn detail, and CSV exports.

Who may open the usage dashboard is decided by the frontend. The API only
requires a valid chatbot login token and returns full question text, generated
SQL and answers.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Iterator
from datetime import date
from typing import Any

from .. import schemas
from .base import (
    HELPFUL_MIN_RATING,
    OK,
    RATED_FOR_SUCCESS,
    SQL_REPAIRED_BADGE,
    AnalyticsFilters,
    Repository,
    filtered_turns_cte,
    percent,
    rounded,
    step_label,
)
from .overview import OverviewRepository

SLOW_THRESHOLD_SECONDS = 20.0
FAILED_STATUSES = ("failed", "error")
MAX_EXPORT_ROWS = 100_000
FOLLOW_UP_BADGE = "Follow-up"
SLOW_BADGE = "Slow"

# Fixed SQL fragments per quick filter (never built from user input).
_QUICK_FILTERS: dict[str, str] = {
    "all": "",
    "failed": "AND status IN ('failed', 'error')",
    "not_helpful": "AND user_rating IS NOT NULL AND user_rating < :helpful",
    "slow": "AND total_latency_seconds > :slow",
}


def _like_pattern(text: str) -> str:
    escaped = text.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _badges(row: Any) -> list[str]:
    badges = []
    if row["has_sql_repaired"]:
        badges.append(SQL_REPAIRED_BADGE)
    if row["is_follow_up"]:
        badges.append(FOLLOW_UP_BADGE)
    if (row["total_latency_seconds"] or 0) > SLOW_THRESHOLD_SECONDS:
        badges.append(SLOW_BADGE)
    return badges


def _question(row: Any) -> str:
    return row["question_text"] or ""


def safe_csv_cell(value: Any) -> Any:
    """Neutralise spreadsheet formulas: text starting with = + - @ is prefixed with '."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def csv_lines(header: list[str], rows: Iterator[list[Any]]) -> Iterator[str]:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    yield buffer.getvalue()
    for row in rows:
        buffer.seek(0)
        buffer.truncate()
        writer.writerow([safe_csv_cell(v) for v in row])
        yield buffer.getvalue()


class ConversationRepository(Repository):
    def _conversation_where(self, *, search: str | None, quick_filter: str) -> tuple[str, dict[str, Any]]:
        clauses = [_QUICK_FILTERS[quick_filter]]
        params: dict[str, Any] = {"helpful": HELPFUL_MIN_RATING, "slow": SLOW_THRESHOLD_SECONDS}
        if search:
            fields = ["user_name", "user_email", "user_id", "question_text"]
            clauses.append(
                "AND (" + " OR ".join(f"lower(COALESCE({f}, '')) LIKE :search ESCAPE '\\'" for f in fields) + ")"
            )
            params["search"] = _like_pattern(search)
        return " ".join(c for c in clauses if c), params

    def conversations(
        self,
        f: AnalyticsFilters,
        *,
        search: str | None = None,
        quick_filter: str = "all",
        page: int = 1,
        page_size: int = 25,
    ) -> schemas.ConversationsResponse:
        where, params = self._conversation_where(search=search, quick_filter=quick_filter)
        total = self._turns(f, f"SELECT COUNT(*) AS n FROM f WHERE 1 = 1 {where}", params)[0]["n"]
        rows = self._turns(
            f,
            f"""
            SELECT p.*,
                   (SELECT COUNT(*) FROM chatbot_step_analytics s WHERE s.turn_id = p.turn_id) AS steps
            FROM (
                SELECT * FROM f
                WHERE 1 = 1 {where}
                ORDER BY local_ts DESC, turn_id ASC
                LIMIT :limit OFFSET :skip
            ) p
            ORDER BY p.local_ts DESC, p.turn_id ASC
            """,
            {**params, "limit": page_size, "skip": (page - 1) * page_size},
        )
        return schemas.ConversationsResponse(
            filters=f.applied(),
            search=search,
            quick_filter=quick_filter,
            page=page,
            page_size=page_size,
            total_records=total,
            total_pages=math.ceil(total / page_size) if total else 0,
            items=[
                schemas.ConversationItem(
                    turn_id=r["turn_id"],
                    timestamp=r["local_ts"],
                    session_id=r["session_id"],
                    user_id=r["user_id"],
                    user_name=r["user_name"] or r["user_email"] or r["user_id"],
                    department=r["department"],
                    country=r["work_country"],
                    question=_question(r),
                    subject_area=r["subject_area"],
                    status=r["status"],
                    badges=_badges(r),
                    steps=r["steps"],
                    tokens=r["total_tokens"] or 0,
                    cost_usd=rounded(r["cost"]) or 0.0,
                    latency_seconds=rounded(r["total_latency_seconds"], 3) or 0.0,
                    user_rating=r["user_rating"],
                )
                for r in rows
            ],
        )

    def conversation_detail(self, turn_id: str) -> schemas.ConversationDetail | None:
        turn = self._conn.execute(
            "SELECT *, datetime(created_at, :tz) AS local_ts FROM chatbot_turn_analytics WHERE turn_id = :id",
            {"tz": f"{self.utc_offset_minutes:+d} minutes", "id": turn_id},
        ).fetchone()
        if turn is None:
            return None
        steps = self._conn.execute(
            "SELECT * FROM chatbot_step_analytics WHERE turn_id = :id ORDER BY step_order",
            {"id": turn_id},
        ).fetchall()
        call_rows: dict[str, list[Any]] = {}
        for c in self._conn.execute(
            "SELECT * FROM chatbot_llm_call_analytics WHERE turn_id = :id ORDER BY step_id, call_order",
            {"id": turn_id},
        ):
            call_rows.setdefault(c["step_id"], []).append(c)
        trace = []
        for s in steps:
            try:
                calls = len((json.loads(s["step_detail_json"] or "{}") or {}).get("llm_calls") or [])
            except (TypeError, ValueError):
                calls = 0
            step_calls = call_rows.get(s["step_id"], [])
            calls = max(calls, sum(1 for c in step_calls if (c["call_kind"] or "llm") == "llm"))
            trace.append(
                schemas.PipelineTraceStep(
                    step_order=s["step_order"],
                    step_name=s["step_name"],
                    label=step_label(s["step_name"]),
                    model_name=s["model_name"],
                    input_tokens=s["input_tokens"] or 0,
                    output_tokens=s["output_tokens"] or 0,
                    cached_tokens=s["cached_tokens"] or 0,
                    thinking_tokens=s["thinking_tokens"] or 0,
                    latency_seconds=rounded(s["latency_seconds"], 4) or 0.0,
                    cost_usd=rounded(s["cost_usd"]) or 0.0,
                    status=s["step_status"],
                    error_message=s["error_message"] or None,
                    llm_calls=calls,
                    calls=[_call_trace(c) for c in step_calls],
                )
            )
        return schemas.ConversationDetail(
            turn_id=turn["turn_id"],
            session_id=turn["session_id"],
            timestamp=turn["local_ts"],
            question=_question(turn),
            user=schemas.ConversationUser(
                user_id=turn["user_id"],
                name=turn["user_name"],
                email=turn["user_email"],
                department=turn["department"],
                country=turn["work_country"],
            ),
            subject_area=turn["subject_area"],
            status=turn["status"],
            badges=_badges(turn),
            is_follow_up=bool(turn["is_follow_up"]),
            has_sql_repaired=bool(turn["has_sql_repaired"]),
            total_cost_usd=rounded(turn["total_cost_usd"]) or 0.0,
            tokens=schemas.TokenBreakdown(
                total=turn["total_tokens"] or 0,
                input_uncached=turn["input_tokens_uncached"] or 0,
                input_cached=turn["input_tokens_cached"] or 0,
                output_thinking=turn["output_tokens_thinking"] or 0,
                output_answer=turn["output_tokens_answer"] or 0,
            ),
            latency_seconds=rounded(turn["total_latency_seconds"], 4) or 0.0,
            user_rating=turn["user_rating"],
            generated_sql=turn["generated_sql"],
            answer_text=turn["answer_text"],
            steps=trace,
        )

    # -- CSV exports -------------------------------------------------------

    def export_conversations(self, f: AnalyticsFilters, *, search: str | None, quick_filter: str) -> Iterator[str]:
        where, params = self._conversation_where(search=search, quick_filter=quick_filter)
        cte, base = filtered_turns_cte(f)
        cursor = self._conn.execute(
            cte
            + f"""
            SELECT f.*,
                   (SELECT COUNT(*) FROM chatbot_step_analytics s WHERE s.turn_id = f.turn_id) AS steps
            FROM f
            WHERE 1 = 1 {where}
            ORDER BY local_ts DESC, turn_id ASC
            LIMIT :limit
            """,
            {**base, **params, "limit": MAX_EXPORT_ROWS},
        )
        header = [
            "turn_id",
            "timestamp_local",
            "user_id",
            "user_name",
            "user_email",
            "department",
            "country",
            "subject_area",
            "question",
            "status",
            "badges",
            "steps",
            "total_tokens",
            "cost_usd",
            "latency_seconds",
            "user_rating",
        ]

        def rows() -> Iterator[list[Any]]:
            for r in cursor:
                yield [
                    r["turn_id"],
                    r["local_ts"],
                    r["user_id"],
                    r["user_name"],
                    r["user_email"],
                    r["department"],
                    r["work_country"],
                    r["subject_area"],
                    _question(r),
                    r["status"],
                    "; ".join(_badges(r)),
                    r["steps"],
                    r["total_tokens"] or 0,
                    rounded(r["cost"]) or 0.0,
                    rounded(r["total_latency_seconds"], 4) or 0.0,
                    r["user_rating"],
                ]

        return csv_lines(header, rows())

    def export_top_users(self, f: AnalyticsFilters) -> Iterator[str]:
        overview = OverviewRepository(self._conn, self.utc_offset_minutes)
        first = overview.top_users(f, page=1, page_size=1)
        result = overview.top_users(f, page=1, page_size=max(1, min(first.total_users, MAX_EXPORT_ROWS)))
        header = [
            "user_id",
            "name",
            "department",
            "country",
            "questions",
            "sessions",
            "llm_cost_usd",
            "share_of_cost_pct",
            "helpful_pct",
            "last_active",
            "status",
        ]
        rows = (
            [
                r.user_id,
                r.name,
                r.department,
                r.country,
                r.questions,
                r.sessions,
                r.llm_cost_usd,
                r.share_of_cost_pct,
                r.helpful_pct,
                r.last_active,
                r.status,
            ]
            for r in result.rows
        )
        return csv_lines(header, rows)

    def export_daily_metrics(self, f: AnalyticsFilters) -> Iterator[str]:
        turns = {
            date.fromisoformat(r["day"]): r
            for r in self._turns(
                f,
                f"""
                SELECT date(local_ts) AS day,
                       COUNT(*) AS questions,
                       COUNT(DISTINCT user_id) AS users,
                       COALESCE(SUM({OK}), 0) AS ok,
                       COALESCE(SUM({RATED_FOR_SUCCESS}), 0) AS rated_for_success,
                       COALESCE(SUM(cost), 0) AS cost,
                       AVG(total_latency_seconds) AS avg_latency
                FROM f GROUP BY day
                """,
            )
        }
        calls = {
            date.fromisoformat(r["day"]): r
            for r in self._calls(
                f,
                """
                SELECT date(local_ts) AS day,
                       COALESCE(SUM(CASE WHEN kind != 'cache_storage' THEN 1 ELSE 0 END), 0) AS calls,
                       COALESCE(SUM(in_uncached + in_cached), 0) AS tokens_in,
                       COALESCE(SUM(out_thinking + out_answer), 0) AS tokens_out
                FROM calls GROUP BY day
                """,
            )
        }
        header = [
            "date",
            "questions",
            "unique_users",
            "success_rate_pct",
            "llm_cost_usd",
            "llm_calls",
            "tokens_in",
            "tokens_out",
            "avg_response_seconds",
        ]

        def rows() -> Iterator[list[Any]]:
            for d in f.date_range():
                t, c = turns.get(d), calls.get(d)
                yield [
                    d.isoformat(),
                    t["questions"] if t else 0,
                    t["users"] if t else 0,
                    rounded(percent(t["ok"], t["rated_for_success"]), 2) if t else None,
                    rounded(t["cost"]) if t else 0.0,
                    c["calls"] if c else 0,
                    c["tokens_in"] if c else 0,
                    c["tokens_out"] if c else 0,
                    rounded(t["avg_latency"], 3) if t else None,
                ]

        return csv_lines(header, rows())


def _call_trace(c: Any) -> schemas.LlmCallTrace:
    return schemas.LlmCallTrace(
        call_id=c["call_id"],
        provider=c["provider"],
        requested_model=c["requested_model"],
        response_model=c["response_model"],
        billed_model=c["billed_model"] or "",
        rerouted=bool(c["rerouted"]),
        service_tier=c["service_tier"],
        status=c["status"],
        error_message=c["error_message"],
        latency_seconds=c["latency_seconds"],
        input_tokens_uncached=c["input_tokens_uncached"],
        input_tokens_cached=c["input_tokens_cached"],
        input_tokens_cache_write=c["input_tokens_cache_write"],
        output_tokens_thinking=c["output_tokens_thinking"],
        output_tokens_answer=c["output_tokens_answer"],
        cost_usd=rounded(c["cost_usd"]) or 0.0,
        input_cost_usd=rounded(c["input_cost_usd"]) or 0.0,
        cached_input_cost_usd=rounded(c["cached_input_cost_usd"]) or 0.0,
        cache_write_cost_usd=rounded(c["cache_write_cost_usd"]) or 0.0,
        output_cost_usd=rounded(c["output_cost_usd"]) or 0.0,
        priced=bool(c["priced"]),
        price_source=c["price_source"],
        price_id=c["price_id"],
        input_per_million=c["input_per_million"],
        cached_input_per_million=c["cached_input_per_million"],
        output_per_million=c["output_per_million"],
    )
