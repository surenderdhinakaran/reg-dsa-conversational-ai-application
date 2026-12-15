"""Live pricing, repricing, crash-safe telemetry journal, ratings, retention and access."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# _restore_reloaded_modules is an autouse fixture; importing it activates it here too.
from test_api_routes import _load_api, _restore_reloaded_modules  # noqa: F401

from app.analytics import journal, store
from app.analytics import writer as writer_mod
from app.analytics.journal import TelemetryJournal, recover_orphaned_journals
from app.analytics.pricing import book as pricing
from app.analytics.pricing import catalog as price_catalog
from app.analytics.pricing.book import ModelPrice, TokenUsage, calculate_cost
from app.analytics.pricing.repricing import reprice_unpriced_steps
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import set_turn_rating, write_turn
from app.analytics.writer import AnalyticsWriter

# --------------------------------------------------------------------------- catalog parsing


def _sku(description, units=0, nanos=0, base_unit="count", factor=1, tiers=None):
    rates = tiers or [{"startUsageAmount": 0, "unitPrice": {"currencyCode": "USD", "units": str(units), "nanos": nanos}}]
    return {
        "description": description,
        "pricingInfo": [
            {"pricingExpression": {"baseUnit": base_unit, "baseUnitConversionFactor": factor, "tieredRates": rates}}
        ],
    }


CATALOG_SKUS = [
    # 0.30 USD per 1M tokens expressed per token (nanos), as the catalog does.
    _sku("Gemini 2.5 Flash Text Input", nanos=300),
    _sku("Gemini 2.5 Flash Cached Text Input", nanos=30),
    _sku("Gemini 2.5 Flash Text Output", units=0, nanos=2500),
    _sku("Gemini 2.5 Flash Image Output", nanos=30000),  # not text: ignored
    _sku("Gemini 2.5 Pro Text Input", nanos=1250),
    _sku("Gemini 2.5 Pro Text Output", nanos=10000),
    _sku("Gemini 2.5 Pro Long Context Text Input", nanos=2500),
    _sku("Gemini 2.5 Pro Long Context Text Output", nanos=15000),
    # Priced per 1,000 tokens instead of per token.
    _sku("Gemini 2.5 Flash-Lite Text Input", nanos=100000, factor=1000),
    _sku("Gemini 2.5 Flash-Lite Text Output", nanos=400000, factor=1000),
    _sku("Gemini 2.5 Flash Batch Text Input", nanos=150),  # batch: ignored
    _sku("Gemini 1.5 Pro Text Input Characters", nanos=1, base_unit="char"),  # not tokens: ignored
]


def test_catalog_skus_become_model_prices():
    parsed = [p for p in (price_catalog.parse_sku(s) for s in CATALOG_SKUS) if p]
    prices = price_catalog.build_model_prices(parsed)
    assert set(prices) == {"gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"}
    flash = prices["gemini-2.5-flash"]
    assert (flash.input_uncached, flash.input_cached, flash.output) == pytest.approx((0.30, 0.03, 2.50))
    pro = prices["gemini-2.5-pro"]
    assert (pro.long_input_uncached, pro.long_output) == pytest.approx((2.50, 15.0))
    lite = prices["gemini-2.5-flash-lite"]
    assert (lite.input_uncached, lite.output) == pytest.approx((0.10, 0.40))
    assert lite.input_cached == pytest.approx(0.10)  # no cached SKU: falls back to input rate


def test_steady_state_tier_is_used_not_the_free_tier():
    sku = _sku(
        "Gemini 2.5 Flash Text Input",
        tiers=[
            {"startUsageAmount": 0, "unitPrice": {"units": "0", "nanos": 0}},
            {"startUsageAmount": 1000, "unitPrice": {"units": "0", "nanos": 300}},
        ],
    )
    assert price_catalog.parse_sku(sku).per_million == pytest.approx(0.30)


def test_fetch_catalog_pages_services_and_skus():
    calls = []

    def http_get(url, headers):
        calls.append(url)
        assert headers.get("X-Goog-Api-Key") == "k"
        if "/services?" in url:
            return {"services": [{"name": "services/AAA", "displayName": "Gemini API"},
                                 {"name": "services/BBB", "displayName": "Cloud Storage"}]}
        if "pageToken=p2" in url:
            return {"skus": CATALOG_SKUS[3:]}
        return {"skus": CATALOG_SKUS[:3], "nextPageToken": "p2"}

    prices, source = price_catalog.fetch_catalog_prices(api_key="k", service_names=["Gemini API"], http_get=http_get)
    assert "gemini-2.5-pro" in dict(prices) and source == "Cloud Billing Catalog: Gemini API"
    assert {p.provider for _, p in prices} == {"google"}
    assert any("services/AAA/skus" in u and "currencyCode=USD" in u for u in calls)
    assert not any("key=" in u for u in calls)  # the key is sent in a header only
    assert not any("services/BBB" in u for u in calls)


def test_fetch_catalog_fails_clearly_when_service_missing():
    with pytest.raises(price_catalog.CatalogError, match="not found|None of"):
        price_catalog.fetch_catalog_prices(
            api_key="k", service_names=["Gemini API"], http_get=lambda u, h: {"services": []}
        )


def test_long_context_prompt_uses_long_rates():
    pricing.install_prices(
        {"gemini-2.5-pro": ModelPrice(1.25, 0.125, 10.0, long_input_uncached=2.5, long_output=15.0)}, source="t"
    )
    short = calculate_cost("gemini-2.5-pro", TokenUsage(input_uncached=200_000, output_answer=1_000_000))
    long = calculate_cost("gemini-2.5-pro", TokenUsage(input_uncached=200_001, output_answer=1_000_000))
    assert short.cost_usd == pytest.approx(0.25 + 10.0)
    assert long.cost_usd == pytest.approx(200_001 * 2.5 / 1e6 + 15.0)


# --------------------------------------------------------------------------- refresher


def test_failed_refresh_keeps_previous_prices_and_success_triggers_repricing():
    pricing.install_prices({"gemini-2.5-flash": ModelPrice(1, 1, 1)}, source="previous")
    outcomes = iter([RuntimeError("catalog down"), ({"gemini-2.5-flash": ModelPrice(2, 2, 2)}, "fresh")])
    repriced = []

    def fetch():
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    refresher = price_catalog.PriceRefresher(fetch=fetch, on_success=lambda: repriced.append(True))
    assert refresher.refresh_once() is False
    assert pricing.current_prices()["gemini-2.5-flash"].output == 1
    assert "catalog down" in pricing.price_status()["last_error"]
    assert refresher.refresh_once() is True
    assert pricing.current_prices()["gemini-2.5-flash"].output == 2
    assert pricing.price_status()["source"] == "fresh" and pricing.price_status()["last_error"] is None
    assert repriced == [True]


def test_refresher_backs_off_after_failures():
    attempts = []

    def fetch():
        attempts.append(time.monotonic())
        raise RuntimeError("down")

    refresher = price_catalog.PriceRefresher(fetch=fetch, initial_retry_seconds=0.05, max_retry_seconds=0.2)
    refresher.start()
    time.sleep(0.5)
    refresher.stop()
    gaps = [b - a for a, b in zip(attempts, attempts[1:])]
    assert len(attempts) >= 3
    assert gaps[1] > gaps[0] * 1.5  # waits grow


# --------------------------------------------------------------------------- helpers


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "analytics.db")
    ensure_analytics_schema(path)
    return path


def _turn(turn_id, email="ana@example.com", created_at=None, cost=0.0, **extra):
    return {
        "turn_id": turn_id,
        "session_id": "s1",
        "user_id": email,
        "user_email": email,
        "question_text": f"question {turn_id}",
        "status": "success",
        "total_cost_usd": cost,
        "created_at": created_at or datetime.now(UTC).isoformat(),
        **extra,
    }


def _step(turn_id, step_id, *, priced=True, cost=0.0, model="gemini-2.5-flash", tokens=(1000, 0, 0, 500)):
    call = {
        "model": model,
        "input_tokens_uncached": tokens[0],
        "input_tokens_cached": tokens[1],
        "output_tokens_thinking": tokens[2],
        "output_tokens_answer": tokens[3],
        "cost_usd": cost,
        "priced": priced,
    }
    return {
        "step_id": step_id,
        "turn_id": turn_id,
        "step_order": 1,
        "step_name": "generate_sql",
        "model_name": model,
        "input_tokens": tokens[0] + tokens[1],
        "output_tokens": tokens[3],
        "cached_tokens": tokens[1],
        "thinking_tokens": tokens[2],
        "cost_usd": cost,
        "priced": 1 if priced else 0,
        "step_status": "success",
        "step_detail_json": json.dumps({"llm_calls": [call], "priced": priced}),
        "created_at": datetime.now(UTC).isoformat(),
    }


def _rows(db_path, sql, params=()):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


# --------------------------------------------------------------------------- repricing


def test_unpriced_steps_are_repriced_once_prices_load(db_path):
    write_turn(db_path, _turn("t1"), [_step("t1", "s1", priced=False)])
    write_turn(db_path, _turn("t2", cost=9.0), [_step("t2", "s2", priced=True, cost=9.0)])
    pricing.clear_prices()
    assert reprice_unpriced_steps(db_path) == 0  # still no prices

    pricing.install_prices({"gemini-2.5-flash": ModelPrice(0.30, 0.03, 2.50)}, source="t")
    assert reprice_unpriced_steps(db_path) == 1
    expected = (1000 * 0.30 + 500 * 2.50) / 1e6
    (cost, priced, detail), = _rows(db_path, "SELECT cost_usd, priced, step_detail_json FROM chatbot_step_analytics WHERE step_id='s1'")
    assert (cost, priced) == (pytest.approx(expected), 1)
    assert json.loads(detail)["llm_calls"][0]["repriced"] is True
    assert _rows(db_path, "SELECT total_cost_usd FROM chatbot_turn_analytics WHERE turn_id='t1'")[0][0] == pytest.approx(expected)
    # Already-priced history is never rewritten.
    assert _rows(db_path, "SELECT cost_usd FROM chatbot_step_analytics WHERE step_id='s2'")[0][0] == 9.0
    assert reprice_unpriced_steps(db_path) == 0


def test_tracker_marks_steps_unpriced_when_no_price_is_loaded(tmp_path):
    from app.analytics.tracker import TurnTelemetryTracker, _current_step, record_llm_usage

    class Sink:
        def submit(self, turn, steps):
            self.turn, self.steps = turn, steps

    pricing.clear_prices()
    sink = Sink()
    tracker = TurnTelemetryTracker(question="q", writer=sink)
    step = tracker.start_step("generate_sql")
    token = _current_step.set(step)
    record_llm_usage("gemini-2.5-flash", TokenUsage(input_uncached=10, output_answer=5))
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    assert sink.steps[0]["priced"] == 0 and sink.steps[0]["cost_usd"] == 0.0


def test_schema_migration_backfills_priced_flag_from_json(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE chatbot_step_analytics (step_id TEXT PRIMARY KEY, turn_id TEXT NOT NULL, step_order INTEGER NOT NULL,"
        " step_name TEXT NOT NULL, model_name TEXT, latency_seconds REAL NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0,"
        " output_tokens INTEGER NOT NULL DEFAULT 0, cached_tokens INTEGER NOT NULL DEFAULT 0, thinking_tokens INTEGER NOT NULL DEFAULT 0,"
        " cost_usd REAL NOT NULL DEFAULT 0, step_status TEXT NOT NULL, error_message TEXT, step_detail_json TEXT, created_at TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO chatbot_step_analytics (step_id, turn_id, step_order, step_name, step_status, step_detail_json, created_at)"
                 " VALUES ('a','t',1,'x','success','{\"priced\": false}','2026-01-01'), ('b','t',1,'x','success','{\"priced\": true}','2026-01-01')")
    conn.commit()
    conn.close()
    ensure_analytics_schema(path)
    assert dict(_rows(path, "SELECT step_id, priced FROM chatbot_step_analytics")) == {"a": 0, "b": 1}


# --------------------------------------------------------------------------- journal + crash recovery


def _dead_journal(directory, records):
    """A journal left behind by a process that no longer exists (lock file not held)."""
    journal_id = f"99999-{uuid.uuid4().hex[:12]}"
    (directory / f"{journal_id}.lock").write_bytes(b"\0")
    with open(directory / f"{journal_id}.jsonl", "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
        handle.write('{"kind": "turn", "turn": {"turn_id": "torn')  # torn last line from a crash
    return journal_id


def test_crashed_process_journal_is_replayed_and_deleted(db_path, tmp_path):
    journal_dir = tmp_path / "journal"
    journal_dir.mkdir()
    meta = {"turn_id": "crashed", "user_email": "ana@example.com", "question_text": "q", "created_at": "2026-11-20T10:00:00+00:00"}
    step = _step("crashed", "cs1", priced=True, cost=0.004)
    _dead_journal(journal_dir, [
        {"kind": "turn", "turn": _turn("done1", cost=0.01), "steps": [_step("done1", "ds1", cost=0.01)]},
        {"kind": "step", "turn_meta": meta, "step": step},
    ])
    assert recover_orphaned_journals(db_path, str(journal_dir)) == 2
    statuses = dict(_rows(db_path, "SELECT turn_id, status FROM chatbot_turn_analytics"))
    assert statuses == {"done1": "success", "crashed": "interrupted"}
    assert _rows(db_path, "SELECT total_cost_usd FROM chatbot_turn_analytics WHERE turn_id='crashed'")[0][0] == pytest.approx(0.004)
    assert list(journal_dir.iterdir()) == []


def test_live_process_journal_is_not_touched(db_path, tmp_path):
    journal = TelemetryJournal(str(tmp_path / "journal"))
    journal.append({"kind": "turn", "turn": _turn("live"), "steps": []})
    assert recover_orphaned_journals(db_path, str(journal.directory)) == 0
    assert journal.path.exists()
    journal.close(delete=True)


def test_interrupted_turn_never_overwrites_a_complete_one(db_path, tmp_path):
    write_turn(db_path, _turn("t1", cost=0.5), [])
    journal_dir = tmp_path / "journal"
    journal_dir.mkdir()
    _dead_journal(journal_dir, [{"kind": "step", "turn_meta": {"turn_id": "t1"}, "step": _step("t1", "s9")}])
    recover_orphaned_journals(db_path, str(journal_dir))
    assert _rows(db_path, "SELECT status FROM chatbot_turn_analytics WHERE turn_id='t1'")[0][0] == "success"


def test_writer_survives_sqlite_failure_by_replaying_its_journal(db_path, tmp_path, monkeypatch):
    real_write = writer_mod.write_turn
    failures = {"left": 1}

    def flaky(path, turn, steps, **kwargs):
        if failures["left"]:
            failures["left"] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real_write(path, turn, steps, **kwargs)

    monkeypatch.setattr(writer_mod, "write_turn", flaky)
    writer = AnalyticsWriter(db_path, journal_dir=str(tmp_path / "journal"), idle_poll_seconds=0.05)
    writer.begin_turn("t1")
    writer.submit(_turn("t1"), [_step("t1", "s1")])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not _rows(db_path, "SELECT 1 FROM chatbot_turn_analytics WHERE turn_id='t1'"):
        time.sleep(0.05)
    assert _rows(db_path, "SELECT turn_id FROM chatbot_turn_analytics") == [("t1",)]
    assert writer.stats["write_failures"] == 1
    writer.close()


def test_full_queue_keeps_turns_in_journal(db_path, tmp_path):
    writer = AnalyticsWriter(db_path, max_queue=1, journal_dir=str(tmp_path / "journal"), idle_poll_seconds=0.05)
    writer._stop.set()  # freeze the writer thread so the queue fills
    time.sleep(0.1)
    assert writer.submit(_turn("a"), []) is True
    assert writer.submit(_turn("b"), []) is True  # queue full, but journaled
    assert writer.stats["queue_full"] == 1
    turns = {t["turn_id"] for t, _, _ in journal.turns_from_records(writer.journal.read(), include_incomplete=False)}
    assert turns == {"a", "b"}
    writer.journal.close(delete=False)


def test_clean_shutdown_deletes_journal(db_path, tmp_path):
    writer = AnalyticsWriter(db_path, journal_dir=str(tmp_path / "journal"), idle_poll_seconds=0.05)
    writer.submit(_turn("t1"), [])
    path = writer.journal.path
    writer.close()
    assert not path.exists()
    assert _rows(db_path, "SELECT turn_id FROM chatbot_turn_analytics") == [("t1",)]


def test_journal_rotates_when_idle_and_large(db_path, tmp_path):
    writer = AnalyticsWriter(db_path, journal_dir=str(tmp_path / "journal"), rotate_bytes=10, idle_poll_seconds=0.05)
    first = writer.journal.path
    writer.submit(_turn("t1"), [])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and writer.journal.path == first:
        time.sleep(0.05)
    assert writer.journal.path != first and not first.exists()
    writer.close()


# --------------------------------------------------------------------------- ratings + retention


def test_rating_is_kept_when_the_turn_is_rewritten(db_path):
    write_turn(db_path, _turn("t1"), [])
    assert set_turn_rating(db_path, "t1", "ANA@example.com", 1) == "ok"
    write_turn(db_path, _turn("t1", cost=1.0), [])  # e.g. journal replay
    assert _rows(db_path, "SELECT user_rating, total_cost_usd FROM chatbot_turn_analytics")[0] == (1, 1.0)
    assert set_turn_rating(db_path, "t1", "other@example.com", 0) == "forbidden"
    assert set_turn_rating(db_path, "missing", "ana@example.com", 0) == "not_found"


def test_retention_purges_old_turns_and_their_steps(db_path):
    old = (datetime.now(UTC) - timedelta(days=40)).isoformat()
    write_turn(db_path, _turn("old", created_at=old), [_step("old", "os")])
    write_turn(db_path, _turn("new"), [_step("new", "ns")])
    assert store.purge_older_than(db_path, 0) == 0
    assert store.purge_older_than(db_path, 30) == 1
    assert _rows(db_path, "SELECT turn_id FROM chatbot_turn_analytics") == [("new",)]
    assert _rows(db_path, "SELECT step_id FROM chatbot_step_analytics") == [("ns",)]


# --------------------------------------------------------------------------- API: access, feedback, login


def _analytics_app(db_path, claims):
    from app import auth
    from app.analytics.queries import AnalyticsQueries
    from app.routers import analytics as analytics_router

    def repository():
        conn = sqlite3.connect(db_path)
        try:
            yield AnalyticsQueries.on(conn, 240)
        finally:
            conn.close()

    app = FastAPI()
    app.include_router(analytics_router.router, prefix="/api/chatbot")
    app.dependency_overrides[analytics_router.get_queries] = repository
    app.dependency_overrides[auth.get_current_user] = lambda: claims
    return TestClient(app)


def test_any_logged_in_user_can_read_analytics(db_path):
    # Which users see the dashboard is decided by the frontend; the API needs only a valid login.
    client = _analytics_app(db_path, {"email": "x@example.com"})
    assert client.get("/api/chatbot/analytics/overview/kpis").status_code == 200


def test_pricing_status_reports_source_and_unpriced_steps(db_path):
    write_turn(db_path, _turn("t1"), [_step("t1", "s1", priced=False)])
    body = _analytics_app(db_path, {"email": "x@example.com"}).get(
        "/api/chatbot/analytics/pricing/status"
    ).json()
    assert body["loaded"] is True and body["source"] == "test fixture"
    assert body["unpriced_steps"] == 1
    assert {m["model"] for m in body["models"]} == {"gemini-2.5-flash", "gemini-2.5-pro"}


@pytest.fixture
def api_client(db_path, monkeypatch):
    monkeypatch.setenv("CHAT_HISTORY_DB", db_path)
    api = _load_api(monkeypatch)
    monkeypatch.setattr(api, "get_default_writer", lambda: None)
    api.app.dependency_overrides[api.get_current_user] = lambda: {"email": "ana@example.com"}
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_feedback_rates_own_turn_only(api_client, db_path):
    write_turn(db_path, _turn("t1"), [])
    write_turn(db_path, _turn("t2", email="bob@example.com"), [])
    assert api_client.post("/api/chatbot/feedback", json={"turn_id": "t1", "rating": 1}).json()["rating"] == 1
    assert api_client.post("/api/chatbot/feedback", json={"turn_id": "t2", "rating": 0}).status_code == 403
    assert api_client.post("/api/chatbot/feedback", json={"turn_id": "nope", "rating": 0}).status_code == 404
    assert api_client.post("/api/chatbot/feedback", json={"turn_id": "t1", "rating": 5}).status_code == 422
    assert _rows(db_path, "SELECT user_rating FROM chatbot_turn_analytics WHERE turn_id='t1'")[0][0] == 1


def _login_api(monkeypatch, *, require: bool):
    monkeypatch.setenv("AZURE_AD_TENANT_ID", "tenant")
    monkeypatch.setenv("AZURE_AD_CLIENT_ID", "client")
    monkeypatch.setenv("AUTH_REQUIRE_AZURE_TOKEN", "1" if require else "0")
    api = _load_api(monkeypatch)
    monkeypatch.setattr(api, "lookup_user", lambda email: {"EMAILID": email})
    monkeypatch.setattr(api, "create_access_token", lambda email, extra_claims=None, cfg=None: "token")
    return api, TestClient(api.app)


def test_login_requires_azure_token_when_enforced(monkeypatch):
    _, client = _login_api(monkeypatch, require=True)
    assert client.post("/api/chatbot/auth/login", json={"email": "ana@example.com"}).status_code == 401


def test_login_rejects_token_for_another_user(monkeypatch):
    from app.azure_ad import AzureTokenError

    api, client = _login_api(monkeypatch, require=True)

    def verify(token, **kwargs):
        if kwargs["expected_email"] != "ana@example.com":
            raise AzureTokenError("different user")
        return {"preferred_username": "ana@example.com"}

    monkeypatch.setattr(api, "verify_id_token", verify)
    ok = client.post("/api/chatbot/auth/login", json={"email": "ana@example.com", "id_token": "t"})
    bad = client.post("/api/chatbot/auth/login", json={"email": "boss@example.com", "id_token": "t"})
    assert ok.status_code == 200 and bad.status_code == 401


def test_login_without_enforcement_still_accepts_plain_email(monkeypatch):
    _, client = _login_api(monkeypatch, require=False)
    assert client.post("/api/chatbot/auth/login", json={"email": "ana@example.com"}).status_code == 200


def test_verify_id_token_checks_signature_audience_issuer_and_user():
    import jwt as pyjwt
    from cryptography.hazmat.primitives.asymmetric import rsa

    from app.azure_ad import AzureTokenError, verify_id_token

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    class Jwks:
        def get_signing_key_from_jwt(self, token):
            return type("K", (), {"key": key.public_key()})()

    now = int(time.time())
    claims = {"aud": "client", "iss": "https://login.microsoftonline.com/tenant/v2.0", "iat": now, "exp": now + 600,
              "preferred_username": "Ana@Example.com"}
    good = pyjwt.encode(claims, key, algorithm="RS256")
    assert verify_id_token(good, tenant_id="tenant", client_id="client", expected_email="ana@example.com", jwks_client=Jwks())
    with pytest.raises(AzureTokenError):
        verify_id_token(good, tenant_id="tenant", client_id="other-app", expected_email="ana@example.com", jwks_client=Jwks())
    with pytest.raises(AzureTokenError):
        verify_id_token(good, tenant_id="tenant", client_id="client", expected_email="boss@example.com", jwks_client=Jwks())
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = pyjwt.encode(claims, other_key, algorithm="RS256")
    with pytest.raises(AzureTokenError):
        verify_id_token(forged, tenant_id="tenant", client_id="client", expected_email="ana@example.com", jwks_client=Jwks())
