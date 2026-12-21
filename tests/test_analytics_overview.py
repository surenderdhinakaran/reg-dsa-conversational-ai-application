"""Overview-tab analytics: aggregations, last-period (LP) variance math, filters, and the API.

The fixture seeds a small, hand-computed dataset. Times are written as LOCAL
times at UTC+4 (the default analytics offset) and stored in UTC, so the tests
also prove that day boundaries and time-of-day slots use local time.

Current period: 2026-10-08 .. 2026-10-14 (7 days)  ->  LP: 2026-10-01 .. 2026-10-07

turn user dept    country local time          status        cost  lat rating session  subject    LLM calls
T1   u1   Sales   UAE     10-08 05:30 (AM)    success       0.10  10  1      s1       Revenue    pro .08, flash .02
T2   u1   Sales   UAE     10-08 12:00 (Mid)   success       0.20  20  0      s1       Revenue    flash .20
T3   u1   Sales   UAE     10-10 17:00 (PM)    error         0.30  30  -      s2       Inventory  pro .30
T4   u2   Finance KSA     10-14 23:30 (Night) success       0.40  40  -      default  Revenue    flash .40
T5   u2   Finance KSA     10-14 02:00 (Night) cancelled     0.00   5  -      default  -          -
T6   u3   Sales   UAE     10-12 08:00 (Mid)   clarification 0.05  15  1      default  Revenue    flash .05
T7   u2   Finance KSA     10-08 00:10 (Night) success       0.05  10  -      s9       Revenue    flash .05
X1   u1   Sales   UAE     10-15 00:30         success       9.99   1  -      s3       Revenue    (next day: outside period)
L1   u1   Sales   UAE     10-02 10:00         success       0.50  50  1      s0       Revenue    (LP)
L2   u1   Sales   UAE     10-07 23:50         error         0.10  10  0      s0       Revenue    (LP)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.analytics.queries import AnalyticsQueries
from app.analytics.queries.base import AnalyticsFilters, clean_filter_value, variance_pct, variance_pts
from app.analytics.queries.overview import OverviewRepository
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import write_turn

OFFSET = 240
START = date(2026, 10, 8)
END = date(2026, 10, 14)

_TURNS = [
    # id, user, dept, country, local time, status, cost, latency, rating, session, subject, calls
    ("T1", "u1", "Sales", "UAE", "2026-10-08 05:30", "success", 0.10, 10, 1, "s1", "Revenue",
     [("gemini-2.5-pro", 0.08), ("gemini-2.5-flash", 0.02)]),
    ("T2", "u1", "Sales", "UAE", "2026-10-08 12:00", "success", 0.20, 20, 0, "s1", "Revenue", [("gemini-2.5-flash", 0.20)]),
    ("T3", "u1", "Sales", "UAE", "2026-10-10 17:00", "error", 0.30, 30, None, "s2", "Inventory", [("gemini-2.5-pro", 0.30)]),
    ("T4", "u2", "Finance", "KSA", "2026-10-14 23:30", "success", 0.40, 40, None, "default", "Revenue",
     [("gemini-2.5-flash", 0.40)]),
    ("T5", "u2", "Finance", "KSA", "2026-10-14 02:00", "cancelled", 0.0, 5, None, "default", None, []),
    ("T6", "u3", "Sales", "UAE", "2026-10-12 08:00", "clarification", 0.05, 15, 1, "default", "Revenue",
     [("gemini-2.5-flash", 0.05)]),
    ("T7", "u2", "Finance", "KSA", "2026-10-08 00:10", "success", 0.05, 10, None, "s9", "Revenue", [("gemini-2.5-flash", 0.05)]),
    ("X1", "u1", "Sales", "UAE", "2026-10-15 00:30", "success", 9.99, 1, None, "s3", "Revenue", [("gemini-2.5-pro", 9.99)]),
    ("L1", "u1", "Sales", "UAE", "2026-10-02 10:00", "success", 0.50, 50, 1, "s0", "Revenue", [("gemini-2.5-pro", 0.50)]),
    ("L2", "u1", "Sales", "UAE", "2026-10-07 23:50", "error", 0.10, 10, 0, "s0", "Revenue", [("gemini-2.5-flash", 0.10)]),
]


def _utc_iso(local: str) -> str:
    moment = datetime.strptime(local, "%Y-%m-%d %H:%M") - timedelta(minutes=OFFSET)
    return moment.replace(tzinfo=UTC).isoformat()


@pytest.fixture
def db_path(tmp_path) -> str:
    path = str(tmp_path / "analytics.db")
    ensure_analytics_schema(path)
    for tid, user, dept, country, local, status, cost, latency, rating, session, subject, calls in _TURNS:
        created = _utc_iso(local)
        turn = {
            "turn_id": tid,
            "session_id": session,
            "user_id": user,
            "user_name": f"Name {user}",
            "user_email": f"{user}@example.com",
            "department": dept,
            "work_country": country,
            "question_text": f"question {tid}",
            "subject_area": subject,
            "status": status,
            "has_sql_repaired": 0,
            "is_follow_up": 0,
            "total_latency_seconds": latency,
            "total_tokens": 0,
            "input_tokens_uncached": 0,
            "input_tokens_cached": 0,
            "output_tokens_thinking": 0,
            "output_tokens_answer": 0,
            "total_cost_usd": cost,
            "user_rating": rating,
            "created_at": created,
        }
        steps = [
            {
                "step_id": f"{tid}-{i}",
                "turn_id": tid,
                "step_order": i + 1,
                "step_name": "generate_sql",
                "model_name": model,
                "latency_seconds": 1.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_tokens": 0,
                "thinking_tokens": 0,
                "cost_usd": call_cost,
                "step_status": "success",
                "error_message": None,
                "step_detail_json": json.dumps({"llm_calls": [{"model": model, "cost_usd": call_cost}]}),
                "created_at": created,
            }
            for i, (model, call_cost) in enumerate(calls)
        ]
        write_turn(path, turn, steps)
    return path


@pytest.fixture
def repo(db_path):
    conn = sqlite3.connect(db_path)
    yield OverviewRepository(conn, OFFSET)
    conn.close()


def _filters(**overrides) -> AnalyticsFilters:
    values = {"start_date": START, "end_date": END, "utc_offset_minutes": OFFSET}
    values.update(overrides)
    return AnalyticsFilters(**values)


def _cards(response) -> dict:
    return {card.key: card for card in [*response.primary, *response.secondary]}


# --------------------------------------------------------------------------- variance math


def test_variance_pct_is_relative_change():
    assert variance_pct(7, 2) == pytest.approx(250.0)
    assert variance_pct(1.4, 2.0) == pytest.approx(-30.0)
    assert variance_pct(5, 5) == 0.0


def test_variance_pct_without_a_baseline_is_none():
    assert variance_pct(5, 0) is None
    assert variance_pct(5, None) is None
    assert variance_pct(None, 3) is None


def test_variance_pts_is_a_plain_difference():
    assert variance_pts(66.0, 50.0) == pytest.approx(16.0)
    assert variance_pts(40.0, 50.0) == pytest.approx(-10.0)
    assert variance_pts(40.0, None) is None


def test_last_period_is_same_length_immediately_before():
    lp = _filters().previous()
    assert (lp.start_date, lp.end_date) == (date(2026, 10, 1), date(2026, 10, 7))
    single = _filters(start_date=date(2026, 3, 1), end_date=date(2026, 3, 1)).previous()
    assert (single.start_date, single.end_date) == (date(2026, 2, 28), date(2026, 2, 28))


def test_utc_bounds_follow_local_midnight():
    assert _filters().utc_bounds() == ("2026-10-07T20:00:00", "2026-10-14T20:00:00")


@pytest.mark.parametrize("raw, expected", [(None, None), ("", None), ("All", None), (" all ", None), ("Sales", "Sales")])
def test_all_and_blank_mean_no_filter(raw, expected):
    assert clean_filter_value(raw) == expected


# --------------------------------------------------------------------------- KPIs


def test_primary_kpis_and_lp_variance(repo):
    cards = _cards(repo.kpis(_filters()))

    assert cards["questions_asked"].value == 7
    assert cards["questions_asked"].lp_value == 2
    assert cards["questions_asked"].variance_pct == pytest.approx(250.0)

    assert cards["active_users"].value == 3
    assert cards["active_users"].lp_value == 1
    assert cards["active_users"].variance_pct == pytest.approx(200.0)

    assert cards["total_llm_cost"].value == pytest.approx(1.10)
    assert cards["total_llm_cost"].lp_value == pytest.approx(0.60)
    assert cards["total_llm_cost"].variance_pct == pytest.approx(83.33, abs=0.01)

    # 4 successes out of 6 non-cancelled turns, vs 1 of 2 last period.
    success = cards["success_rate"]
    assert success.value == pytest.approx(400 / 6, abs=1e-4)
    assert success.lp_value == pytest.approx(50.0)
    assert success.variance_pts == pytest.approx(16.67, abs=0.01)
    assert success.variance_pct is None


def test_secondary_kpis(repo):
    cards = _cards(repo.kpis(_filters()))
    # Sessions are (user, session_id) pairs: u2/default and u3/default are different.
    assert cards["sessions"].value == 5
    assert cards["questions_per_session"].value == pytest.approx(1.4)
    assert cards["questions_per_session"].lp_value == pytest.approx(2.0)
    assert cards["questions_per_session"].variance_pct == pytest.approx(-30.0)
    assert cards["questions_per_active_user"].value == pytest.approx(7 / 3, abs=1e-6)
    assert cards["avg_cost_per_question"].value == pytest.approx(1.10 / 7, abs=1e-6)
    assert cards["avg_cost_per_question"].lp_value == pytest.approx(0.30)
    assert cards["avg_response_time"].value == pytest.approx(130 / 7, abs=1e-6)
    assert cards["avg_response_time"].lp_value == pytest.approx(30.0)
    helpful = cards["helpful_rating"]
    assert helpful.value == pytest.approx(200 / 3, abs=1e-4)
    assert helpful.lp_value == pytest.approx(50.0)
    assert helpful.variance_pts == pytest.approx(16.67, abs=0.01)


def test_sparklines_cover_every_day_in_local_time(repo):
    cards = _cards(repo.kpis(_filters()))
    questions = [(p.date, p.value) for p in cards["questions_asked"].sparkline]
    assert questions == [
        (date(2026, 10, 8), 3),
        (date(2026, 10, 9), 0),
        (date(2026, 10, 10), 1),
        (date(2026, 10, 11), 0),
        (date(2026, 10, 12), 1),
        (date(2026, 10, 13), 0),
        (date(2026, 10, 14), 2),
    ]
    rates = [p.value for p in cards["success_rate"].sparkline]
    # Days with no questions have no rate rather than 0%.
    assert rates == [100.0, None, 0.0, None, 0.0, None, 100.0]
    cost = [p.value for p in cards["total_llm_cost"].sparkline]
    assert cost[0] == pytest.approx(0.35)
    # Only the four primary cards carry sparklines.
    assert all(card.sparkline is None for key, card in cards.items() if key not in {
        "questions_asked", "active_users", "total_llm_cost", "success_rate"})


def test_empty_period_returns_zeros_and_no_rates(repo):
    cards = _cards(repo.kpis(_filters(start_date=date(2025, 1, 1), end_date=date(2025, 1, 7))))
    assert cards["questions_asked"].value == 0
    assert cards["total_llm_cost"].value == 0
    assert cards["success_rate"].value is None
    assert cards["questions_per_session"].value is None
    assert cards["questions_asked"].variance_pct is None


# --------------------------------------------------------------------------- filters


def test_department_and_country_filters(repo):
    assert _cards(repo.kpis(_filters(department="Sales")))["questions_asked"].value == 4
    assert _cards(repo.kpis(_filters(work_country="KSA")))["questions_asked"].value == 3
    assert _cards(repo.kpis(_filters(department="Sales", work_country="KSA")))["questions_asked"].value == 0


def test_model_filter_counts_turns_using_the_model_and_only_its_cost(repo):
    pro = _cards(repo.kpis(_filters(model="gemini-2.5-pro")))
    assert pro["questions_asked"].value == 2  # T1, T3
    assert pro["total_llm_cost"].value == pytest.approx(0.38)  # T1's pro call + T3
    flash = _cards(repo.kpis(_filters(model="gemini-2.5-flash")))
    assert flash["questions_asked"].value == 5  # T1, T2, T4, T6, T7
    assert flash["total_llm_cost"].value == pytest.approx(0.72)


def test_filter_options(repo):
    options = repo.filter_options()
    assert options.departments == ["Finance", "Sales"]
    assert options.countries == ["KSA", "UAE"]
    assert options.models == ["All", "gemini-2.5-flash", "gemini-2.5-pro"]
    assert options.date_bounds.min_date == date(2026, 10, 2)
    assert options.date_bounds.max_date == date(2026, 10, 15)
    assert options.utc_offset_minutes == OFFSET


def test_filter_models_include_step_models_without_call_rows(db_path):
    """Steps written without per-call rows (older versions) still fill the Model dropdown."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chatbot_llm_call_analytics")
    conn = sqlite3.connect(db_path)
    try:
        options = OverviewRepository(conn, OFFSET).filter_options()
    finally:
        conn.close()
    assert options.models == ["All", "gemini-2.5-flash", "gemini-2.5-pro"]


# --------------------------------------------------------------------------- trends


def test_daily_trend_series(repo):
    daily = repo.trends(_filters()).daily
    assert len(daily) == 7
    first = daily[0]
    assert (first.date, first.total_questions, first.unique_users, first.success_rate) == (date(2026, 10, 8), 3, 2, 100.0)
    last = daily[-1]
    assert (last.total_questions, last.unique_users, last.success_rate) == (2, 1, 100.0)
    assert daily[1].success_rate is None


def test_time_of_day_slots_use_local_hours(repo):
    slots = {s.slot: s for s in repo.trends(_filters()).time_of_day}
    assert [s.slot for s in repo.trends(_filters()).time_of_day] == ["AM", "Midday", "PM", "Night"]
    assert slots["AM"].questions == 1
    assert slots["Midday"].questions == 2
    assert slots["PM"].questions == 1
    assert slots["Night"].questions == 3  # 23:30, 02:00 and 00:10 wrap midnight
    assert slots["Night"].unique_users == 1
    assert slots["Night"].share_pct == pytest.approx(42.86)
    assert sum(s.share_pct for s in slots.values()) == pytest.approx(100.0, abs=0.02)


# --------------------------------------------------------------------------- breakdowns


def test_department_and_subject_shares(repo):
    result = repo.breakdowns(_filters())
    assert [(r.name, r.questions, r.share_pct) for r in result.by_department] == [
        ("Sales", 4, 57.14),
        ("Finance", 3, 42.86),
    ]
    assert [(r.name, r.questions) for r in result.by_subject_area] == [
        ("Revenue", 5),
        ("Inventory", 1),
        ("Unknown", 1),
    ]


def test_day_of_week_averages_over_calendar_days(repo):
    rows = {r.day: r for r in repo.breakdowns(_filters()).by_day_of_week}
    assert list(rows) == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert all(r.days_in_period == 1 for r in rows.values())  # exactly one week
    day = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    oct8 = rows[day[date(2026, 10, 8).weekday()]]
    assert oct8.avg_questions == 3
    assert oct8.avg_cost_usd == pytest.approx(0.35)

    # Over two weeks each weekday occurs twice. Thursdays: 10-08 (3 questions, $0.35)
    # and 10-15 (X1: 1 question, $9.99) -> averages of 2.0 questions and $5.17.
    two_weeks = {r.day: r for r in repo.breakdowns(_filters(start_date=date(2026, 10, 8), end_date=date(2026, 10, 21))).by_day_of_week}
    thursday = two_weeks[day[date(2026, 10, 8).weekday()]]
    assert thursday.days_in_period == 2
    assert thursday.avg_questions == 2.0
    assert thursday.avg_cost_usd == pytest.approx(5.17)
    # A weekday with no questions in either week averages zero, not None.
    assert two_weeks["Fri"].avg_questions == 0.0


def test_country_totals_vs_unique_users(repo):
    rows = [(r.country, r.total_questions, r.unique_users) for r in repo.breakdowns(_filters()).by_country]
    assert rows == [("UAE", 4, 2), ("KSA", 3, 1)]


# --------------------------------------------------------------------------- top users


def test_top_users_columns_and_order(repo):
    result = repo.top_users(_filters())
    assert result.total_users == 3
    assert result.total_pages == 1
    assert [r.user_id for r in result.rows] == ["u1", "u2", "u3"]  # 3, 3 (tie -> id), 1
    u1, u2, u3 = result.rows
    assert (u1.name, u1.department, u1.country) == ("Name u1", "Sales", "UAE")
    assert (u1.questions, u1.sessions) == (3, 2)
    assert u1.llm_cost_usd == pytest.approx(0.60)
    assert u1.share_of_cost_pct == pytest.approx(54.55)
    assert u1.helpful_pct == pytest.approx(50.0)
    assert u1.last_active == "2026-10-10 17:00:00"
    assert u2.sessions == 2
    assert u2.helpful_pct is None  # never rated
    assert u2.last_active == "2026-10-14 23:30:00"
    assert u3.helpful_pct == pytest.approx(100.0)
    assert sum(r.share_of_cost_pct for r in result.rows) == pytest.approx(100.0, abs=0.02)


def test_top_users_pagination_and_sorting(repo):
    page2 = repo.top_users(_filters(), page=2, page_size=2)
    assert (page2.total_users, page2.total_pages) == (3, 2)
    assert [r.user_id for r in page2.rows] == ["u3"]
    by_cost = repo.top_users(_filters(), sort_by="cost")
    assert [r.user_id for r in by_cost.rows] == ["u1", "u2", "u3"]
    by_recent = repo.top_users(_filters(), sort_by="last_active")
    assert [r.user_id for r in by_recent.rows] == ["u2", "u3", "u1"]


def test_top_user_status_uses_last_seven_days_of_period(repo):
    rows = {r.user_id: r for r in repo.top_users(_filters(start_date=date(2026, 10, 1), end_date=date(2026, 10, 21))).rows}
    # Active since 2026-10-15: u1 asked X1 on 10-15, u2 last asked on 10-14.
    assert rows["u1"].status == "Active"
    assert rows["u2"].status == "Inactive"


# --------------------------------------------------------------------------- API


def _make_app(db_path, *, authenticated: bool) -> FastAPI:
    from app import auth
    from app.routers import analytics as analytics_router

    def repository():
        conn = sqlite3.connect(db_path)
        try:
            yield AnalyticsQueries.on(conn, OFFSET)
        finally:
            conn.close()

    app = FastAPI()
    app.include_router(analytics_router.router, prefix="/api/chatbot")
    app.dependency_overrides[analytics_router.get_queries] = repository
    if authenticated:
        app.dependency_overrides[auth.get_current_user] = lambda: {"email": "user@example.com"}
    return app


@pytest.fixture
def client(db_path):
    return TestClient(_make_app(db_path, authenticated=True))


QUERY = {"start_date": "2026-10-08", "end_date": "2026-10-14"}


def test_api_requires_bearer_token(db_path):
    unauthenticated = TestClient(_make_app(db_path, authenticated=False))
    for path in ("filters", "overview/kpis", "overview/trends", "overview/breakdowns", "overview/top-users"):
        assert unauthenticated.get(f"/api/chatbot/analytics/{path}").status_code == 401


def test_api_endpoints_return_aggregates(client):
    filters = client.get("/api/chatbot/analytics/filters").json()
    assert filters["models"][0] == "All"

    kpis = client.get("/api/chatbot/analytics/overview/kpis", params=QUERY).json()
    assert kpis["filters"]["lp_start_date"] == "2026-10-01"
    assert kpis["primary"][0]["key"] == "questions_asked"
    assert kpis["primary"][0]["value"] == 7

    trends = client.get("/api/chatbot/analytics/overview/trends", params=QUERY).json()
    assert len(trends["daily"]) == 7

    breakdowns = client.get("/api/chatbot/analytics/overview/breakdowns", params={**QUERY, "department": "All"}).json()
    assert breakdowns["by_department"][0]["name"] == "Sales"

    users = client.get("/api/chatbot/analytics/overview/top-users", params={**QUERY, "page_size": 2, "sort_by": "cost"}).json()
    assert users["total_pages"] == 2
    assert [r["user_id"] for r in users["rows"]] == ["u1", "u2"]


def test_api_filter_params(client):
    kpis = client.get("/api/chatbot/analytics/overview/kpis", params={**QUERY, "model": "gemini-2.5-pro"}).json()
    assert kpis["filters"]["model"] == "gemini-2.5-pro"
    assert kpis["primary"][0]["value"] == 2


@pytest.mark.parametrize(
    "params",
    [
        {"start_date": "2026-10-14", "end_date": "2026-10-08"},
        {"start_date": "2020-01-01", "end_date": "2026-10-08"},
        {"start_date": "not-a-date"},
    ],
)
def test_api_rejects_bad_dates(client, params):
    assert client.get("/api/chatbot/analytics/overview/kpis", params=params).status_code == 422


@pytest.mark.parametrize("params", [{"page": 0}, {"page_size": 101}, {"sort_by": "name; DROP TABLE x"}])
def test_api_rejects_bad_paging_and_sort(client, params):
    assert client.get("/api/chatbot/analytics/overview/top-users", params=params).status_code == 422


def test_api_defaults_to_last_30_days(client):
    kpis = client.get("/api/chatbot/analytics/overview/kpis").json()
    start = date.fromisoformat(kpis["filters"]["start_date"])
    end = date.fromisoformat(kpis["filters"]["end_date"])
    assert (end - start).days == 29
