"""Employee name/department/country lookup and backfill of stored questions."""

from __future__ import annotations

import sqlite3

import pytest

from app.analytics import employee_directory, user_directory
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import write_turn
from app.analytics.user_directory import UserAttributes


@pytest.fixture(autouse=True)
def _reset_directory():
    yield
    user_directory.register_provider(None)


def _turn(db, tid, email, **extra):
    write_turn(db, {
        "turn_id": tid, "session_id": "s", "user_id": email, "user_email": email, "question_text": "q",
        "status": "success", "total_tokens": 10, "total_cost_usd": 0.01, "created_at": "2026-12-01T10:00:00+00:00",
        **extra,
    }, [])


def test_provider_maps_snowflake_row_and_lookup_caches_it():
    calls = []

    def fetch(email):
        calls.append(email)
        return {"name": "Asha K", "department": "Credit Control", "work_country": "UAE"}

    user_directory.register_provider(employee_directory.make_provider(fetch))
    first = user_directory.lookup("Asha@Example.com")
    assert first == UserAttributes(name="Asha K", department="Credit Control", work_country="UAE")
    assert user_directory.lookup("asha@example.com") == first
    assert calls == ["asha@example.com"]


def test_failing_or_missing_lookup_leaves_fields_empty():
    def boom(email):
        raise RuntimeError("no access")

    user_directory.register_provider(employee_directory.make_provider(boom))
    assert user_directory.lookup("x@example.com") == UserAttributes()
    user_directory.register_provider(employee_directory.make_provider(lambda e: None))
    assert user_directory.lookup("y@example.com") == UserAttributes()


def test_backfill_fills_only_missing_fields(tmp_path):
    db = str(tmp_path / "a.db")
    ensure_analytics_schema(db)
    _turn(db, "t1", "a@example.com")
    _turn(db, "t2", "a@example.com", department="Finance")
    _turn(db, "t3", "b@example.com")
    _turn(db, "t4", "c@example.com", user_name="C", department="Sales", work_country="KSA")
    people = {"a@example.com": UserAttributes("A", "Credit Control", "UAE")}
    n = employee_directory.backfill(db, lambda e: people.get(e, UserAttributes()))
    rows = dict((r[0], r[1:]) for r in sqlite3.connect(db).execute(
        "SELECT turn_id, user_name, department, work_country FROM chatbot_turn_analytics"))
    assert n == 2
    assert rows["t1"] == ("A", "Credit Control", "UAE")
    assert rows["t2"] == ("A", "Finance", "UAE")  # existing value kept
    assert rows["t3"] == (None, None, None)  # unknown employee untouched
    assert rows["t4"] == ("C", "Sales", "KSA")
