"""Cost & Tokens tab: token and cost math, model mix, pipeline steps, projections.

Call costs in the fixture are produced by the real pricing engine; every expected
number below is worked out by hand from the list prices ($ per 1M tokens):
  gemini-2.5-flash: uncached 0.075, cached 0.01875, output 0.30
  gemini-2.5-pro:   uncached 1.25,  cached 0.3125,  output 5.00
  gemini-3-flash-preview: no list price -> $0

Current period 2026-10-01 (Thu) .. 2026-10-07 (Wed); LP 2026-09-24 .. 2026-09-30.
Local times at UTC+4.

A  u1 Sales    10-01 10:00 success
   classify_intent  flash  1000 unc, 0 cached, 0 think, 100 ans   = (75 + 30) / 1e6          = 0.000105
   generate_sql     pro    4000 unc, 6000 cached, 500 think, 200  = (5000 + 1875 + 3500)/1e6 = 0.010375
   execute_sql      (no LLM call)
   generate_answer  flash  3000 unc, 400 ans                      = (225 + 120) / 1e6        = 0.000345
                                                         A: cost 0.010825, tokens 15,200
B  u2 Finance  10-03 15:00 (Saturday) success, SQL repaired
   generate_sql     pro    5000 unc, 5000 cached, 1000 think, 300 = (6250 + 1562.5 + 6500)/1e6 = 0.0143125
   validate_sql     (no LLM call)
   repair_sql       flash  2000 unc, 150 ans                      = (150 + 45) / 1e6         = 0.000195
                    flash  FAILED call (no tokens, no cost)
   generate_answer  flash  2500 unc, 300 ans                      = (187.5 + 90) / 1e6       = 0.0002775
                                                         B: cost 0.014785, tokens 16,250
C  u1 Sales    10-05 09:00 error
   classify_intent  flash  800 unc, 50 ans                        = (60 + 15) / 1e6          = 0.000075
D  u3 (none)   10-07 20:00 success
   chart            gemini-3-flash-preview 1000 unc, 100 ans      = unpriced                 = 0
E  u1 Sales    09-28 12:00 (LP) success
   generate_sql     pro    2000 unc, 100 ans                      = (2500 + 500) / 1e6       = 0.003
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, date, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.analytics.pricing.book import TokenUsage, calculate_cost
from app.analytics.queries import AnalyticsQueries
from app.analytics.queries.base import AnalyticsFilters
from app.analytics.queries.cost import CostRepository, model_family
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import write_turn
from app.analytics.tracker import (
    CONFIG_KEY,
    TurnTelemetryTracker,
    build_usage_callback,
    record_llm_failure,
    record_llm_usage,
    track_node,
)

OFFSET = 240
START = date(2026, 10, 1)
END = date(2026, 10, 7)
PRO, FLASH, UNPRICED = "gemini-2.5-pro", "gemini-2.5-flash", "gemini-3-flash-preview"


def call(model, unc=0, cached=0, think=0, ans=0, status="success"):
    return (model, unc, cached, think, ans, status)


_TURNS = [
    # id, user, dept, local time, status, repaired, steps [(name, [calls])]
    ("A", "u1", "Sales", "2026-10-01 10:00", "success", 0, [
        ("classify_intent", [call(FLASH, 1000, ans=100)]),
        ("generate_sql", [call(PRO, 4000, 6000, 500, 200)]),
        ("execute_sql", []),
        ("generate_answer", [call(FLASH, 3000, ans=400)]),
    ]),
    ("B", "u2", "Finance", "2026-10-03 15:00", "success", 1, [
        ("generate_sql", [call(PRO, 5000, 5000, 1000, 300)]),
        ("validate_sql", []),
        ("repair_sql", [call(FLASH, 2000, ans=150), call(FLASH, status="error")]),
        ("generate_answer", [call(FLASH, 2500, ans=300)]),
    ]),
    ("C", "u1", "Sales", "2026-10-05 09:00", "error", 0, [
        ("classify_intent", [call(FLASH, 800, ans=50)]),
    ]),
    ("D", "u3", None, "2026-10-07 20:00", "success", 0, [
        ("chart", [call(UNPRICED, 1000, ans=100)]),
    ]),
    ("E", "u1", "Sales", "2026-09-28 12:00", "success", 0, [
        ("generate_sql", [call(PRO, 2000, ans=100)]),
    ]),
]

COST = {"A": 0.010825, "B": 0.014785, "C": 0.000075, "D": 0.0, "E": 0.003}
TOTAL_COST = COST["A"] + COST["B"] + COST["C"] + COST["D"]  # 0.025685


def _utc_iso(local: str) -> str:
    moment = datetime.strptime(local, "%Y-%m-%d %H:%M") - timedelta(minutes=OFFSET)
    return moment.replace(tzinfo=UTC).isoformat()


def _seed(path: str) -> None:
    ensure_analytics_schema(path)
    for tid, user, dept, local, status, repaired, steps in _TURNS:
        created = _utc_iso(local)
        step_rows, turn_cost, turn_tokens = [], 0.0, 0
        for order, (name, calls) in enumerate(steps, start=1):
            llm_calls = []
            for model, unc, cached, think, ans, call_status in calls:
                usage = TokenUsage(input_uncached=unc, input_cached=cached, output_thinking=think, output_answer=ans)
                cost = calculate_cost(model, usage)
                llm_calls.append({
                    "model": model,
                    "input_tokens_uncached": unc,
                    "input_tokens_cached": cached,
                    "output_tokens_thinking": think,
                    "output_tokens_answer": ans,
                    "cost_usd": cost.cost_usd,
                    "priced": cost.priced,
                    "status": call_status,
                })
                turn_cost += cost.cost_usd
                turn_tokens += usage.total
            step_rows.append({
                "step_id": uuid.uuid4().hex,
                "turn_id": tid,
                "step_order": order,
                "step_name": name,
                "model_name": None,
                "latency_seconds": 1.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_tokens": 0,
                "thinking_tokens": 0,
                "cost_usd": sum(c["cost_usd"] for c in llm_calls),
                "step_status": "success",
                "error_message": None,
                "step_detail_json": json.dumps({"llm_calls": llm_calls}) if llm_calls else None,
                "created_at": created,
            })
        write_turn(path, {
            "turn_id": tid,
            "session_id": "s",
            "user_id": user,
            "user_name": None,
            "user_email": f"{user}@example.com",
            "department": dept,
            "work_country": None,
            "question_text": f"secret question {tid}",
            "subject_area": "Revenue",
            "status": status,
            "has_sql_repaired": repaired,
            "is_follow_up": 0,
            "total_latency_seconds": 1.0,
            "total_tokens": turn_tokens,
            "input_tokens_uncached": 0,
            "input_tokens_cached": 0,
            "output_tokens_thinking": 0,
            "output_tokens_answer": 0,
            "total_cost_usd": turn_cost,
            "user_rating": None,
            "created_at": created,
        }, step_rows)


@pytest.fixture
def db_path(tmp_path) -> str:
    path = str(tmp_path / "cost.db")
    _seed(path)
    return path


@pytest.fixture
def repo(db_path):
    conn = sqlite3.connect(db_path)
    yield CostRepository(conn, OFFSET)
    conn.close()


def _filters(**overrides) -> AnalyticsFilters:
    values = {"start_date": START, "end_date": END, "utc_offset_minutes": OFFSET}
    values.update(overrides)
    return AnalyticsFilters(**values)


def _cards(response) -> dict:
    return {c.key: c for c in [*response.primary, *response.secondary]}


# --------------------------------------------------------------------------- fixture sanity


def test_fixture_costs_match_hand_calculation():
    assert calculate_cost(PRO, TokenUsage(4000, 6000, 500, 200)).cost_usd == pytest.approx(0.010375)
    assert calculate_cost(PRO, TokenUsage(5000, 5000, 1000, 300)).cost_usd == pytest.approx(0.0143125)
    assert calculate_cost(FLASH, TokenUsage(2500, 0, 0, 300)).cost_usd == pytest.approx(0.0002775)
    assert TOTAL_COST == pytest.approx(0.025685)


# --------------------------------------------------------------------------- totals and KPIs


def test_cost_totals_sum_every_call(repo):
    t = repo.cost_totals(_filters())
    assert (t.questions, t.users) == (4, 3)
    assert (t.calls, t.failed) == (9, 1)
    assert t.cost == pytest.approx(TOTAL_COST)
    assert (t.in_uncached, t.in_cached, t.out_thinking, t.out_answer) == (19_300, 11_000, 1_500, 1_600)
    assert (t.tokens_in, t.tokens_out, t.total_tokens) == (30_300, 3_100, 33_400)
    assert t.total_tokens == 15_200 + 16_250 + 850 + 1_100  # per-turn totals agree


def test_cost_kpi_cards(repo):
    cards = _cards(repo.cost_kpis(_filters()))

    total = cards["total_llm_cost"]
    assert total.value == pytest.approx(TOTAL_COST)
    assert total.lp_value == pytest.approx(0.003)
    assert total.variance_pct == pytest.approx((TOTAL_COST - 0.003) / 0.003 * 100, abs=0.01)  # 756.17%

    assert cards["avg_cost_per_question"].value == pytest.approx(TOTAL_COST / 4)
    assert cards["avg_cost_per_question"].lp_value == pytest.approx(0.003)
    assert cards["cost_per_active_user"].value == pytest.approx(TOTAL_COST / 3)

    tokens_in = cards["tokens_in"]
    assert tokens_in.value == 30_300
    assert tokens_in.lp_value == 2_000
    assert tokens_in.variance_pct == pytest.approx(1415.0)
    assert tokens_in.details["cached_tokens"] == 11_000
    assert tokens_in.details["uncached_tokens"] == 19_300
    assert tokens_in.details["cache_hit_rate_pct"] == pytest.approx(36.3036, abs=1e-4)

    tokens_out = cards["tokens_out"]
    assert tokens_out.value == 3_100
    assert tokens_out.details["thinking_tokens"] == 1_500
    assert tokens_out.details["answer_tokens"] == 1_600
    assert tokens_out.details["thinking_share_pct"] == pytest.approx(48.3871, abs=1e-4)


def test_cost_secondary_cards(repo):
    cards = _cards(repo.cost_kpis(_filters()))
    assert cards["llm_calls"].value == 9
    assert cards["llm_calls"].lp_value == 1
    assert cards["failed_calls"].value == 1
    assert cards["failed_calls"].details["failed_pct"] == pytest.approx(11.1111, abs=1e-4)
    assert cards["calls_per_question"].value == pytest.approx(2.25)
    avg_tokens = cards["avg_tokens_per_question"]
    assert avg_tokens.value == pytest.approx(8_350)
    assert avg_tokens.details == {"avg_input_tokens": 7_575, "avg_output_tokens": 775}
    assert avg_tokens.lp_value == pytest.approx(2_100)
    # Rate cards report the change in percentage points (LP had no cache hits, no thinking).
    assert cards["cache_hit_rate"].lp_value == 0
    assert cards["cache_hit_rate"].variance_pts == pytest.approx(36.30)
    assert cards["thinking_share"].variance_pts == pytest.approx(48.39)
    assert cards["cache_hit_rate"].variance_pct is None


def test_month_projection_scales_mtd_to_full_month(repo):
    projection = repo.cost_kpis(_filters()).month_projection
    assert projection.month == "2026-10"
    assert (projection.mtd_start, projection.mtd_end) == (date(2026, 10, 1), END)
    assert (projection.days_elapsed, projection.days_in_month) == (7, 31)
    assert projection.mtd_cost_usd == pytest.approx(TOTAL_COST)
    assert projection.projected_cost_usd == pytest.approx(TOTAL_COST / 7 * 31, abs=1e-6)
    assert projection.is_complete is False


def test_month_projection_ignores_start_date_and_is_exact_for_a_full_month(repo):
    narrow = repo.month_projection(_filters(start_date=date(2026, 10, 5)))
    assert narrow.mtd_cost_usd == pytest.approx(TOTAL_COST)
    full = repo.month_projection(_filters(end_date=date(2026, 10, 31)))
    assert full.is_complete is True
    assert full.projected_cost_usd == pytest.approx(full.mtd_cost_usd)
    september = repo.month_projection(_filters(start_date=date(2026, 9, 1), end_date=date(2026, 9, 30)))
    assert september.mtd_cost_usd == pytest.approx(0.003)


def test_model_filter_applies_per_call(repo):
    pro = repo.cost_totals(_filters(model=PRO))
    assert (pro.questions, pro.calls) == (2, 2)  # turns A and B
    assert pro.cost == pytest.approx(0.010375 + 0.0143125)
    assert pro.tokens_in == 20_000
    flash = repo.cost_totals(_filters(model=FLASH))
    assert (flash.questions, flash.calls, flash.failed) == (3, 6, 1)
    assert flash.cost == pytest.approx(0.000105 + 0.000345 + 0.000195 + 0.0002775 + 0.000075)


def test_department_filter(repo):
    sales = repo.cost_totals(_filters(department="Sales"))
    assert (sales.questions, sales.calls) == (2, 4)
    assert sales.cost == pytest.approx(COST["A"] + COST["C"])


# --------------------------------------------------------------------------- trends


def test_daily_cost_stacks_by_model(repo):
    result = repo.cost_trends(_filters())
    assert [m.model for m in result.models] == [PRO, FLASH, UNPRICED]  # by total cost
    assert [m.family for m in result.models] == ["pro", "flash", "flash"]
    assert [m.priced for m in result.models] == [True, True, False]
    by_day = {p.date: p for p in result.daily}
    assert len(result.daily) == 7
    oct1 = by_day[date(2026, 10, 1)]
    assert oct1.by_model[PRO] == pytest.approx(0.010375)
    assert oct1.by_model[FLASH] == pytest.approx(0.00045)
    assert oct1.total_cost_usd == pytest.approx(COST["A"])
    assert by_day[date(2026, 10, 2)].total_cost_usd == 0
    assert set(by_day[date(2026, 10, 2)].by_model) == {PRO, FLASH, UNPRICED}
    assert sum(p.total_cost_usd for p in result.daily) == pytest.approx(TOTAL_COST)


def test_cost_trend_summary(repo):
    summary = repo.cost_trends(_filters()).summary
    assert (summary.weekday_days, summary.weekend_days) == (5, 2)
    assert summary.weekday_avg_cost_usd == pytest.approx((COST["A"] + COST["C"] + COST["D"]) / 5)
    assert summary.weekend_avg_cost_usd == pytest.approx(COST["B"] / 2)
    assert summary.peak_date == date(2026, 10, 3)
    assert summary.peak_cost_usd == pytest.approx(COST["B"])


def test_cost_trend_summary_without_cost(repo):
    summary = repo.cost_trends(_filters(start_date=date(2025, 1, 1), end_date=date(2025, 1, 3))).summary
    assert summary.peak_date is None
    assert summary.weekday_avg_cost_usd == 0


# --------------------------------------------------------------------------- model mix


def test_model_mix_table(repo):
    result = repo.model_mix(_filters())
    assert result.total_calls == 9
    assert result.total_cost_usd == pytest.approx(TOTAL_COST)
    rows = {r.model: r for r in result.rows}
    assert [r.model for r in result.rows] == [PRO, FLASH, UNPRICED]

    assert (rows[PRO].calls, rows[PRO].failed_calls, rows[PRO].total_tokens) == (2, 0, 22_000)
    assert rows[PRO].cost_usd == pytest.approx(0.0246875)
    assert rows[PRO].calls_share_pct == pytest.approx(22.22)
    assert rows[PRO].cost_share_pct == pytest.approx(96.12)
    assert rows[PRO].avg_cost_per_call_usd == pytest.approx(0.01234375, abs=1e-6)

    assert (rows[FLASH].calls, rows[FLASH].failed_calls, rows[FLASH].total_tokens) == (6, 1, 10_300)
    assert rows[FLASH].cost_usd == pytest.approx(0.0009975)
    assert rows[FLASH].calls_share_pct == pytest.approx(66.67)
    assert rows[FLASH].cost_share_pct == pytest.approx(3.88)

    assert rows[UNPRICED].priced is False
    assert rows[UNPRICED].cost_usd == 0
    assert sum(r.calls_share_pct for r in result.rows) == pytest.approx(100.0, abs=0.02)


def test_model_mix_insight(repo):
    assert repo.model_mix(_filters()).insight == (
        "gemini-2.5-pro accounts for 96% of LLM cost from 22% of calls. "
        "gemini-2.5-flash handles 67% of calls for 4% of cost. "
        "No price yet for gemini-3-flash-preview, so its cost shows as $0 until a price is added "
        "(calls are repriced automatically)."
    )
    assert repo.model_mix(_filters(start_date=date(2025, 1, 1), end_date=date(2025, 1, 2))).insight == (
        "No LLM calls in this period."
    )
    assert repo.model_mix(_filters(model=UNPRICED)).insight == (
        (
        "1 LLM calls with no recorded cost. No price yet for gemini-3-flash-preview, so its cost shows as $0 "
        "until a price is added (calls are repriced automatically)."
    )
    )


@pytest.mark.parametrize(
    "model, family",
    [(PRO, "pro"), (FLASH, "flash"), ("gemini-3.1-pro-preview", "pro"), ("gemini-2.5-flash-lite", "flash"), ("x", "other")],
)
def test_model_family(model, family):
    assert model_family(model) == family


# --------------------------------------------------------------------------- pipeline steps


def test_pipeline_steps(repo):
    result = repo.pipeline_steps(_filters())
    assert result.total_cost_usd == pytest.approx(TOTAL_COST)
    assert [(r.step_name, r.model) for r in result.rows] == [
        ("generate_sql", PRO),
        ("generate_answer", FLASH),
        ("repair_sql", FLASH),
        ("classify_intent", FLASH),
        ("chart", UNPRICED),
    ]
    rows = {r.step_name: r for r in result.rows}

    sql = rows["generate_sql"]
    assert (sql.label, sql.calls) == ("SQL generation", 2)
    assert sql.avg_input_tokens == 10_000  # (10,000 + 10,000) / 2
    assert sql.avg_output_tokens == 1_000  # (700 + 1,300) / 2
    assert sql.cost_share_pct == pytest.approx(96.12)

    repair = rows["repair_sql"]
    assert (repair.label, repair.calls, repair.failed_calls) == ("SQL repair", 2, 1)
    assert repair.avg_input_tokens == 2_000  # the failed call is excluded from averages
    assert repair.avg_output_tokens == 150
    assert repair.cost_usd == pytest.approx(0.000195)

    intent = rows["classify_intent"]
    assert (intent.label, intent.avg_input_tokens, intent.avg_output_tokens) == ("Intent detection", 900, 75)
    assert rows["chart"].label == "Chart selection"
    assert "execute_sql" not in rows  # no LLM call, nothing to cost
    assert sum(r.cost_share_pct for r in result.rows) == pytest.approx(100.0, abs=0.02)


# --------------------------------------------------------------------------- token composition


def test_token_composition(repo):
    result = repo.token_composition(_filters())
    assert result.total_tokens == 33_400
    parts = {p.part: p for p in result.parts}
    assert parts["input_uncached"].tokens == 19_300
    assert parts["input_cached"].tokens == 11_000
    assert parts["output_thinking"].tokens == 1_500
    assert parts["output_answer"].tokens == 1_600
    assert parts["input_uncached"].share_pct == pytest.approx(57.78)
    assert parts["input_cached"].share_pct == pytest.approx(32.93)
    assert parts["output_thinking"].share_pct == pytest.approx(4.49)
    assert parts["output_answer"].share_pct == pytest.approx(4.79)
    assert sum(p.tokens for p in result.parts) == result.total_tokens


def test_department_cost_breakdown(repo):
    rows = repo.token_composition(_filters()).by_department
    assert [r.department for r in rows] == ["Finance", "Sales", "Unknown"]
    finance, sales, unknown = rows
    assert (finance.questions, finance.total_cost_usd) == (1, pytest.approx(COST["B"]))
    assert (sales.questions, sales.total_cost_usd) == (2, pytest.approx(COST["A"] + COST["C"]))
    assert sales.avg_cost_per_question_usd == pytest.approx((COST["A"] + COST["C"]) / 2)
    assert (unknown.questions, unknown.total_cost_usd) == (1, 0)


# --------------------------------------------------------------------------- expensive questions


def test_expensive_questions_show_question_text(repo):
    result = repo.expensive_questions(_filters())
    assert [r.turn_id for r in result.rows] == ["B", "A", "C", "D"]
    b = result.rows[0]
    assert b.question == "secret question B"
    assert b.badges == ["SQL repaired"]
    assert (b.steps, b.tokens) == (4, 16_250)
    assert b.cost_usd == pytest.approx(COST["B"])
    assert b.timestamp == "2026-10-03 15:00:00"
    assert b.user_name == "u2@example.com"  # no name recorded -> email
    a = result.rows[1]
    assert (a.badges, a.steps, a.tokens) == ([], 4, 15_200)


def test_expensive_questions_limit(repo):
    result = repo.expensive_questions(_filters(), limit=2)
    assert [r.turn_id for r in result.rows] == ["B", "A"]


def test_expensive_questions_with_model_filter_count_only_that_models_tokens(repo):
    rows = {r.turn_id: r for r in repo.expensive_questions(_filters(model=PRO)).rows}
    assert set(rows) == {"A", "B"}
    assert rows["B"].tokens == 11_300
    assert rows["B"].cost_usd == pytest.approx(0.0143125)


# --------------------------------------------------------------------------- failed-call telemetry


def test_failed_llm_calls_are_recorded_with_no_tokens_or_cost():
    class Writer:
        def __init__(self):
            self.records = []

        def submit(self, turn, steps):
            self.records.append((turn, steps))

    writer = Writer()
    tracker = TurnTelemetryTracker(question="q", writer=writer)

    def node(state):
        record_llm_usage(FLASH, TokenUsage(input_uncached=100, output_answer=10))
        record_llm_failure(FLASH, TimeoutError("deadline exceeded"), 3.0)
        return {}

    track_node("repair_sql", node)({}, {"configurable": {CONFIG_KEY: tracker}})
    tracker.finish()
    turn, steps = writer.records[0]
    calls = json.loads(steps[0]["step_detail_json"])["llm_calls"]
    assert [c["status"] for c in calls] == ["success", "error"]
    assert calls[1]["error"] == "TimeoutError: deadline exceeded"
    assert calls[1]["cost_usd"] == 0
    assert turn["total_tokens"] == 110


def test_langchain_callback_records_failed_calls():
    class Writer:
        def __init__(self):
            self.records = []

        def submit(self, turn, steps):
            self.records.append((turn, steps))

    writer = Writer()
    tracker = TurnTelemetryTracker(question="q", writer=writer)
    callback = build_usage_callback(PRO)

    def node(state):
        run_id = uuid.uuid4()
        callback.on_chat_model_start({}, [[]], run_id=run_id)
        callback.on_llm_error(RuntimeError("503"), run_id=run_id)
        return {}

    track_node("generate_sql", node)({}, {"configurable": {CONFIG_KEY: tracker}})
    tracker.finish()
    calls = json.loads(writer.records[0][1][0]["step_detail_json"])["llm_calls"]
    assert calls[0]["status"] == "error"
    assert calls[0]["model"] == PRO


# --------------------------------------------------------------------------- API


def _make_app(db_path, user="user@example.com"):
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
    app.dependency_overrides[auth.get_current_user] = lambda: {"email": user}
    return app


QUERY = {"start_date": "2026-10-01", "end_date": "2026-10-07"}
COST_PATHS = ("kpis", "trends", "model-mix", "pipeline-steps", "token-composition", "expensive-questions")


def test_cost_endpoints_respond(db_path):
    client = TestClient(_make_app(db_path))
    for path in COST_PATHS:
        response = client.get(f"/api/chatbot/analytics/cost/{path}", params=QUERY)
        assert response.status_code == 200, path
    kpis = client.get("/api/chatbot/analytics/cost/kpis", params=QUERY).json()
    assert kpis["primary"][0]["value"] == pytest.approx(TOTAL_COST)
    assert kpis["month_projection"]["days_in_month"] == 31


def test_cost_endpoints_require_token(db_path):
    from app.routers import analytics as analytics_router

    app = FastAPI()
    app.include_router(analytics_router.router, prefix="/api/chatbot")
    client = TestClient(app)
    for path in COST_PATHS:
        assert client.get(f"/api/chatbot/analytics/cost/{path}").status_code == 401


def test_expensive_questions_api_returns_question_text(db_path):
    url = "/api/chatbot/analytics/cost/expensive-questions"
    rows = TestClient(_make_app(db_path)).get(url, params={**QUERY, "limit": 1}).json()["rows"]
    assert len(rows) == 1
    assert rows[0]["question"] == "secret question B"
    assert "question_masked" not in rows[0]


@pytest.mark.parametrize("limit", [0, 51])
def test_expensive_questions_limit_is_bounded(db_path, limit):
    client = TestClient(_make_app(db_path))
    response = client.get("/api/chatbot/analytics/cost/expensive-questions", params={**QUERY, "limit": limit})
    assert response.status_code == 422
