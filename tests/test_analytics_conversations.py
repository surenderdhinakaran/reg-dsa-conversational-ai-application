"""Conversation Log tab, CSV export, and login tokens.

Fixture (local times at UTC+4, period 2026-10-01 .. 2026-10-07):

turn user        dept    when         status   latency rating follow-up repaired subject      question
c1   u1 Alice    Sales   10-01 09:00  success  12      1      no        yes      Revenue      revenue by brand
c2   u2 Bob      Finance 10-02 10:00  error    35      -      no        no       Inventory    stock aging report
c3   u3 Carol    Sales   10-03 11:00  success  25      0      yes       no       Revenue      and last year?
c4   u1 Alice    Sales   10-04 12:00  failed    5      -      no        no       (none)       =HYPERLINK("http://x")
c5   u2 Bob      Finance 10-05 13:00  success   8      1      no        no       Receivables  100% of_receivables
c6   u1 Alice    Sales   09-20 08:00  success   3      -      no        no       Revenue      (outside the period)
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# _restore_reloaded_modules is an autouse fixture; importing it activates it here too.
from test_api_routes import _load_api, _restore_reloaded_modules  # noqa: F401

from app.analytics.queries import AnalyticsQueries
from app.analytics.queries.base import AnalyticsFilters
from app.analytics.queries.conversations import ConversationRepository, safe_csv_cell
from app.analytics.schema import TURN_COLUMNS, ensure_analytics_schema
from app.analytics.store import write_turn

OFFSET = 240
QUERY = {"start_date": "2026-10-01", "end_date": "2026-10-07"}
BASE = "/api/chatbot/analytics"

_TURNS = [
    # id, user, name, dept, country, local, status, latency, rating, follow_up, repaired, subject, question
    ("c1", "u1", "Alice", "Sales", "UAE", "2026-10-01 09:00", "success", 12, 1, 0, 1, "Revenue", "revenue by brand"),
    ("c2", "u2", "Bob", "Finance", "KSA", "2026-10-02 10:00", "error", 35, None, 0, 0, "Inventory", "stock aging report"),
    ("c3", "u3", "Carol", "Sales", "UAE", "2026-10-03 11:00", "success", 25, 0, 1, 0, "Revenue", "and last year?"),
    ("c4", "u1", "Alice", "Sales", "UAE", "2026-10-04 12:00", "failed", 5, None, 0, 0, None, '=HYPERLINK("http://x")'),
    ("c5", "u2", "Bob", "Finance", "KSA", "2026-10-05 13:00", "success", 8, 1, 0, 0, "Receivables", "100% of_receivables"),
    ("c6", "u1", "Alice", "Sales", "UAE", "2026-09-20 08:00", "success", 3, None, 0, 0, "Revenue", "old question"),
]

C1_STEPS = [
    ("classify_intent", "gemini-2.5-flash", "success", None),
    ("generate_sql", "gemini-2.5-pro", "success", None),
    ("validate_sql", None, "failed", "invalid identifier 'SECRET_COLUMN'"),
    ("repair_sql", "gemini-2.5-flash", "success", None),
    ("execute_sql", None, "success", None),
]


def _utc_iso(local: str) -> str:
    moment = datetime.strptime(local, "%Y-%m-%d %H:%M") - timedelta(minutes=OFFSET)
    return moment.replace(tzinfo=UTC).isoformat()


@pytest.fixture
def db_path(tmp_path) -> str:
    path = str(tmp_path / "conversations.db")
    ensure_analytics_schema(path)
    for tid, user, name, dept, country, local, status, latency, rating, follow, repaired, subject, question in _TURNS:
        created = _utc_iso(local)
        steps = []
        if tid == "c1":
            for order, (step, model, step_status, error) in enumerate(C1_STEPS, start=1):
                calls = [{"model": model, "cost_usd": 0.001}] if model else []
                steps.append({
                    "step_id": f"c1-{order}", "turn_id": "c1", "step_order": order, "step_name": step,
                    "model_name": model, "latency_seconds": order * 1.5, "input_tokens": 100 * order,
                    "output_tokens": 10 * order, "cached_tokens": 0, "thinking_tokens": 5 if model else 0,
                    "cost_usd": 0.001 if model else 0.0, "step_status": step_status, "error_message": error,
                    "step_detail_json": json.dumps({"llm_calls": calls}) if calls else None, "created_at": created,
                })
        write_turn(path, {
            "turn_id": tid, "session_id": f"s-{user}", "user_id": user, "user_name": name,
            "user_email": f"{name.lower()}@example.com", "department": dept, "work_country": country,
            "question_text": question, "subject_area": subject, "status": status, "has_sql_repaired": repaired,
            "is_follow_up": follow, "total_latency_seconds": latency, "total_tokens": 1000,
            "input_tokens_uncached": 600, "input_tokens_cached": 200, "output_tokens_thinking": 50,
            "output_tokens_answer": 150, "total_cost_usd": 0.003, "user_rating": rating, "created_at": created,
            "generated_sql": f"SELECT * FROM SECRET_{tid}", "answer_text": f"confidential answer {tid}",
        }, steps)
    return path


@pytest.fixture
def repo(db_path):
    conn = sqlite3.connect(db_path)
    yield ConversationRepository(conn, OFFSET)
    conn.close()


def _filters(**overrides) -> AnalyticsFilters:
    from datetime import date

    values = {"start_date": date(2026, 10, 1), "end_date": date(2026, 10, 7), "utc_offset_minutes": OFFSET}
    values.update(overrides)
    return AnalyticsFilters(**values)


def _ids(response) -> list[str]:
    return [item.turn_id for item in response.items]


# --------------------------------------------------------------------------- list


def test_list_is_newest_first_with_full_question_text(repo):
    result = repo.conversations(_filters())
    assert (result.total_records, result.total_pages) == (5, 1)
    assert _ids(result) == ["c5", "c4", "c3", "c2", "c1"]
    items = {i.turn_id: i for i in result.items}
    assert items["c1"].question == "revenue by brand"
    assert items["c2"].question == "stock aging report"


def test_list_row_columns(repo):
    c1 = {i.turn_id: i for i in repo.conversations(_filters()).items}["c1"]
    assert c1.timestamp == "2026-10-01 09:00:00"
    assert (c1.user_name, c1.department, c1.country, c1.subject_area) == ("Alice", "Sales", "UAE", "Revenue")
    assert (c1.status, c1.steps, c1.tokens, c1.latency_seconds, c1.user_rating) == ("success", 5, 1000, 12.0, 1)
    assert c1.cost_usd == pytest.approx(0.003)
    assert c1.badges == ["SQL repaired"]
    c3 = {i.turn_id: i for i in repo.conversations(_filters()).items}["c3"]
    assert c3.badges == ["Follow-up", "Slow"]


@pytest.mark.parametrize(
    "quick, expected",
    [
        ("all", ["c5", "c4", "c3", "c2", "c1"]),
        ("failed", ["c4", "c2"]),
        ("not_helpful", ["c3"]),
        ("slow", ["c3", "c2"]),  # latency strictly over 20s
    ],
)
def test_quick_filters(repo, quick, expected):
    assert _ids(repo.conversations(_filters(), quick_filter=quick)) == expected


def test_search_matches_user_name_and_email(repo):
    assert _ids(repo.conversations(_filters(), search="ALI")) == ["c4", "c1"]
    assert _ids(repo.conversations(_filters(), search="bob@example")) == ["c5", "c2"]


def test_search_matches_question_text(repo):
    assert _ids(repo.conversations(_filters(), search="stock")) == ["c2"]


@pytest.mark.parametrize("term", ["100%", "%", "_", "of_rec"])
def test_search_treats_like_wildcards_literally(repo, term):
    assert _ids(repo.conversations(_filters(), search=term)) == ["c5"]


def test_filters_and_pagination(repo):
    assert _ids(repo.conversations(_filters(department="Sales"))) == ["c4", "c3", "c1"]
    page = repo.conversations(_filters(), page=3, page_size=2)
    assert (page.total_records, page.total_pages, _ids(page)) == (5, 3, ["c1"])
    assert repo.conversations(_filters(), page=9, page_size=2).items == []


# --------------------------------------------------------------------------- detail


def test_detail_shows_question_sql_answer_and_errors(repo):
    detail = repo.conversation_detail("c1")
    assert detail.question == "revenue by brand"
    assert detail.generated_sql == "SELECT * FROM SECRET_c1"
    assert detail.answer_text == "confidential answer c1"
    assert [s.step_name for s in detail.steps] == [s[0] for s in C1_STEPS]
    validate = detail.steps[2]
    assert (validate.status, validate.error_message) == ("failed", "invalid identifier 'SECRET_COLUMN'")


def test_detail_fields_and_trace(repo):
    detail = repo.conversation_detail("c1")
    assert detail.timestamp == "2026-10-01 09:00:00"
    assert (detail.user.name, detail.user.email, detail.user.department) == ("Alice", "alice@example.com", "Sales")
    assert detail.tokens.model_dump() == {
        "total": 1000, "input_uncached": 600, "input_cached": 200, "output_thinking": 50, "output_answer": 150,
    }
    assert (detail.latency_seconds, detail.has_sql_repaired, detail.badges) == (12.0, True, ["SQL repaired"])
    sql_step = detail.steps[1]
    assert (sql_step.step_order, sql_step.label, sql_step.model_name) == (2, "SQL generation", "gemini-2.5-pro")
    assert (sql_step.input_tokens, sql_step.output_tokens, sql_step.latency_seconds, sql_step.llm_calls) == (200, 20, 3.0, 1)
    assert detail.steps[4].llm_calls == 0  # warehouse query


def test_detail_missing_turn(repo):
    assert repo.conversation_detail("nope") is None


# --------------------------------------------------------------------------- schema migration


def test_migration_adds_new_columns_to_old_tables(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    old_columns = [c for c in TURN_COLUMNS if c not in ("generated_sql", "answer_text")]
    conn.execute(f"CREATE TABLE chatbot_turn_analytics ({', '.join(old_columns)})")
    conn.commit()
    conn.close()
    ensure_analytics_schema(path)
    ensure_analytics_schema(path)
    conn = sqlite3.connect(path)
    columns = [r[1] for r in conn.execute("PRAGMA table_info(chatbot_turn_analytics)")]
    conn.close()
    assert columns[-2:] == ["generated_sql", "answer_text"]


# --------------------------------------------------------------------------- API


def _client(db_path) -> TestClient:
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
    app.dependency_overrides[analytics_router.get_db_path] = lambda: db_path
    app.dependency_overrides[auth.get_current_user] = lambda: {"email": "user@example.com"}
    return TestClient(app)


def test_api_conversation_list_and_detail(db_path):
    client = _client(db_path)
    page = client.get(f"{BASE}/conversations", params={**QUERY, "quick_filter": "slow"}).json()
    assert (page["total_records"], [i["turn_id"] for i in page["items"]]) == (2, ["c3", "c2"])
    assert page["items"][1]["question"] == "stock aging report"

    detail = client.get(f"{BASE}/conversations/c1").json()
    assert detail["generated_sql"] == "SELECT * FROM SECRET_c1"
    assert detail["answer_text"] == "confidential answer c1"


@pytest.mark.parametrize(
    "path, params, status",
    [
        ("conversations/unknown", {}, 404),
        ("conversations/bad%20id", {}, 422),
        ("conversations", {"quick_filter": "everything"}, 422),
        ("conversations", {"page_size": 101}, 422),
        ("conversations", {"search": "x" * 201}, 422),
        ("export/everything", {}, 422),
    ],
)
def test_api_rejects_bad_input(db_path, path, params, status):
    assert _client(db_path).get(f"{BASE}/{path}", params=params).status_code == status


def test_api_requires_token(db_path):
    from app.routers import analytics as analytics_router

    app = FastAPI()
    app.include_router(analytics_router.router, prefix="/api/chatbot")
    client = TestClient(app)
    for path in ("conversations", "conversations/c1", "export/conversations"):
        assert client.get(f"{BASE}/{path}").status_code == 401


# --------------------------------------------------------------------------- CSV export


def _csv(response) -> list[dict]:
    return list(csv.DictReader(io.StringIO(response.text)))


def test_export_conversations(db_path):
    response = _client(db_path).get(f"{BASE}/export/conversations", params=QUERY)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    disposition = response.headers["content-disposition"]
    assert disposition.startswith('attachment; filename="chatbot_conversations_') and disposition.endswith('.csv"')
    rows = _csv(response)
    assert [r["turn_id"] for r in rows] == ["c5", "c4", "c3", "c2", "c1"]
    assert rows[-1]["question"] == "revenue by brand"
    assert "is_masked" not in rows[-1]


def test_export_conversations_neutralises_formulas(db_path):
    response = _client(db_path).get(f"{BASE}/export/conversations", params=QUERY)
    rows = {r["turn_id"]: r for r in _csv(response)}
    assert rows["c1"]["question"] == "revenue by brand"
    assert rows["c4"]["question"] == "'=HYPERLINK(\"http://x\")"


def test_export_applies_filters(db_path):
    response = _client(db_path).get(
        f"{BASE}/export/conversations", params={**QUERY, "department": "Finance", "quick_filter": "failed"}
    )
    assert [r["turn_id"] for r in _csv(response)] == ["c2"]


def test_export_top_users(db_path):
    response = _client(db_path).get(f"{BASE}/export/top-users", params=QUERY)
    assert 'filename="chatbot_top-users_' in response.headers["content-disposition"]
    rows = _csv(response)
    assert [(r["user_id"], r["questions"]) for r in rows] == [("u1", "2"), ("u2", "2"), ("u3", "1")]


def test_export_daily_metrics(db_path):
    rows = _csv(_client(db_path).get(f"{BASE}/export/daily-metrics", params=QUERY))
    assert len(rows) == 7
    first = rows[0]
    assert (first["date"], first["questions"], first["unique_users"]) == ("2026-10-01", "1", "1")
    assert first["success_rate_pct"] == "100.0"
    assert (first["llm_calls"], first["avg_response_seconds"]) == ("3", "12.0")
    assert rows[5]["questions"] == "0" and rows[5]["success_rate_pct"] == ""


@pytest.mark.parametrize(
    "value, expected",
    [("=1+1", "'=1+1"), ("+cmd", "'+cmd"), ("-2", "'-2"), ("@SUM(A1)", "'@SUM(A1)"), ("ok", "ok"), (-2, -2), (None, None)],
)
def test_safe_csv_cell(value, expected):
    assert safe_csv_cell(value) == expected


# --------------------------------------------------------------------------- login tokens


def _api_with_capture(monkeypatch):
    api = _load_api(monkeypatch)
    captured = {}

    def create_access_token(email, extra_claims=None, cfg=None):
        captured["email"], captured["claims"] = email, extra_claims
        return "signed-token"

    monkeypatch.setattr(api, "create_access_token", create_access_token)
    monkeypatch.setattr(api, "lookup_user", lambda email: {"EMAILID": email.lower()})
    return api, captured


def test_login_token_carries_no_analytics_roles(monkeypatch):
    api, captured = _api_with_capture(monkeypatch)
    body = TestClient(api.app).post("/api/chatbot/auth/login", json={"email": "Someone@Example.com"}).json()
    assert "roles" not in body
    assert "roles" not in captured["claims"]


def test_refresh_keeps_only_access_claims(monkeypatch):
    api, captured = _api_with_capture(monkeypatch)
    api.app.dependency_overrides[api.get_current_user_for_refresh] = lambda: {
        "email": "user@example.com",
        "access": {"pam": "x"},
    }
    body = TestClient(api.app).post("/api/chatbot/auth/refresh").json()
    assert "roles" not in body
    assert captured["claims"] == {"access": {"pam": "x"}}


def test_detail_counts_stored_calls_when_step_json_has_none(db_path):
    """A step whose detail JSON lost its call list still reports the calls stored for it."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE chatbot_step_analytics SET step_detail_json = NULL WHERE turn_id = 'c1'")
        step_id = conn.execute(
            "SELECT step_id FROM chatbot_step_analytics WHERE turn_id = 'c1' AND model_name IS NOT NULL ORDER BY step_order"
        ).fetchone()[0]
        n = conn.execute("SELECT COUNT(*) FROM chatbot_llm_call_analytics WHERE step_id = ?", (step_id,)).fetchone()[0]
    conn = sqlite3.connect(db_path)
    try:
        detail = ConversationRepository(conn, OFFSET).conversation_detail("c1")
    finally:
        conn.close()
    step = next(s for s in detail.steps if s.model_name)
    assert step.llm_calls == n
    assert detail.total_cost_usd > 0 and detail.tokens.total == 1000
