"""Provider-agnostic usage, requested vs answering model, and the versioned price registry."""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.analytics.pricing import book as pricing
from app.analytics.pricing import registry as price_registry
from app.analytics.pricing import sync as price_sync
from app.analytics.pricing.book import ModelPrice, TokenUsage, calculate_cost, model_name_candidates, resolve_price
from app.analytics.pricing.registry import PriceInput
from app.analytics.pricing.repricing import reprice_calls
from app.analytics.pricing.sync import RegistrySync
from app.analytics.providers import infer_provider, read_response
from app.analytics.queries import AnalyticsQueries
from app.analytics.queries.base import local_today
from app.analytics.queries.pricing import PricingRepository
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import write_turn
from app.analytics.tracker import TurnTelemetryTracker, _current_step, model_was_rerouted, record_llm_response
from app.config import settings

FLASH = "gemini-2.5-flash"
SUCCESSOR = "gemini-3-flash-preview"


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "analytics.db")
    ensure_analytics_schema(path, seed_file=None)
    return path


def _rows(db_path, sql, params=()):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


def _genai(prompt, answer, *, cached=0, thoughts=0, model_version=None):
    return SimpleNamespace(
        model_version=model_version,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt,
            cached_content_token_count=cached,
            thoughts_token_count=thoughts,
            candidates_token_count=answer,
        ),
    )


class _Sink:
    def submit(self, turn, steps):
        self.turn, self.steps = turn, steps


def _run_turn(*responses, requested=FLASH):
    """One tracked step making one call per response; returns (turn, steps)."""
    sink = _Sink()
    tracker = TurnTelemetryTracker(question="q", writer=sink)
    step = tracker.start_step("generate_sql")
    token = _current_step.set(step)
    for response in responses:
        record_llm_response(requested, response, 0.5)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    return sink.turn, sink.steps


# --------------------------------------------------------------------------- providers


def test_genai_response_reports_answering_model():
    info = read_response(_genai(1000, 50, cached=200, thoughts=10, model_version="gemini-2.5-flash-001"))
    assert info.response_model == "gemini-2.5-flash-001"
    assert info.usage == TokenUsage(input_uncached=800, input_cached=200, output_thinking=10, output_answer=50)


def test_openai_chat_completion():
    response = {
        "model": "gpt-4o-2024-08-06",
        "usage": {
            "prompt_tokens": 1000, "completion_tokens": 300,
            "prompt_tokens_details": {"cached_tokens": 400},
            "completion_tokens_details": {"reasoning_tokens": 100},
        },
    }
    info = read_response(response)
    assert info.response_model == "gpt-4o-2024-08-06"
    assert info.usage == TokenUsage(input_uncached=600, input_cached=400, output_thinking=100, output_answer=200)


def test_openai_responses_api():
    response = SimpleNamespace(
        model="gpt-5-mini",
        usage=SimpleNamespace(
            input_tokens=500, output_tokens=80,
            input_tokens_details=SimpleNamespace(cached_tokens=100),
            output_tokens_details=SimpleNamespace(reasoning_tokens=30),
        ),
    )
    info = read_response(response)
    assert info.response_model == "gpt-5-mini"
    assert info.usage == TokenUsage(input_uncached=400, input_cached=100, output_thinking=30, output_answer=50)


def test_anthropic_message_counts_cache_writes():
    response = SimpleNamespace(
        type="message",
        model="claude-sonnet-4-5-20250929",
        usage=SimpleNamespace(input_tokens=100, cache_read_input_tokens=900, cache_creation_input_tokens=50, output_tokens=40),
    )
    info = read_response(response)
    assert info.usage == TokenUsage(input_uncached=100, input_cached=900, input_cache_write=50, output_answer=40)
    assert info.usage.input_total == 1050


def test_bedrock_converse():
    info = read_response({"usage": {"inputTokens": 700, "outputTokens": 90, "cacheReadInputTokens": 300}})
    assert info.usage == TokenUsage(input_uncached=700, input_cached=300, output_answer=90)
    assert info.response_model is None  # Converse does not echo the model; the requested id is billed


def test_langchain_message_reads_model_from_response_metadata():
    message = SimpleNamespace(
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "input_token_details": {"cache_read": 20}},
        response_metadata={"model_name": "gemini-3-flash-preview"},
    )
    info = read_response(message)
    assert info.response_model == SUCCESSOR
    assert info.usage == TokenUsage(input_uncached=100, input_cached=20, output_answer=30)


def test_unknown_shapes_never_raise():
    assert read_response(object()).usage == TokenUsage()
    assert read_response(None).response_model is None


@pytest.mark.parametrize(
    "model, provider",
    [
        ("gemini-2.5-pro", "google"),
        ("publishers/google/models/gemini-2.5-flash", "google"),
        ("gpt-4o-mini", "openai"),
        ("o4-mini", "openai"),
        ("claude-sonnet-4-5", "anthropic"),
        ("us.anthropic.claude-3-5-sonnet-20240620-v1:0", "aws_bedrock"),
        ("amazon.nova-pro-v1:0", "aws_bedrock"),
        ("my-custom-model", "unknown"),
    ],
)
def test_infer_provider(model, provider):
    assert infer_provider(model) == provider


# --------------------------------------------------------------------------- names


@pytest.mark.parametrize(
    "name, base",
    [
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("us.anthropic.claude-3-5-sonnet-20240620-v1:0", "claude-3-5-sonnet"),
        ("claude-3-5-sonnet@20240620", "claude-3-5-sonnet"),
        ("gemini-2.5-flash-001", "gemini-2.5-flash"),
        ("gemini-2.5-flash-lite", "gemini-2.5-flash-lite"),
    ],
)
def test_model_name_candidates_end_at_base_name(name, base):
    assert model_name_candidates(name)[-1] == base


def test_dated_builds_resolve_but_siblings_do_not():
    pricing.install_prices({"gpt-4o": ModelPrice(2.5, 1.25, 10.0)}, source="t")
    assert resolve_price("gpt-4o-2024-08-06")[0] == "gpt-4o"
    assert resolve_price("gpt-4o-mini")[1] is None


def test_rerouting_detection_ignores_dated_builds():
    assert model_was_rerouted(FLASH, SUCCESSOR) is True
    assert model_was_rerouted(FLASH, "gemini-2.5-flash-001") is False
    assert model_was_rerouted(FLASH, None) is False


# --------------------------------------------------------------------------- cost follows the answering model


def test_cost_uses_answering_model_and_stores_both_names():
    pricing.install_prices(
        {FLASH: ModelPrice(0.30, 0.03, 2.50), SUCCESSOR: ModelPrice(0.50, 0.05, 3.00)}, source="t"
    )
    turn, steps = _run_turn(_genai(1_000_000, 1_000_000, model_version=SUCCESSOR))
    call = json.loads(steps[0]["step_detail_json"])["llm_calls"][0]
    assert call["requested_model"] == FLASH
    assert call["response_model"] == SUCCESSOR
    assert call["model"] == SUCCESSOR  # billed model
    assert call["rerouted"] is True and call["provider"] == "google"
    assert call["cost_usd"] == pytest.approx(0.50 + 3.00)
    assert call["input_cost_usd"] == pytest.approx(0.50) and call["output_cost_usd"] == pytest.approx(3.00)
    assert call["price"]["input_per_million"] == 0.50 and call["price"]["output_per_million"] == 3.00
    assert steps[0]["model_name"] == SUCCESSOR
    assert turn["total_cost_usd"] == pytest.approx(3.50)


def test_requested_model_is_billed_when_provider_does_not_say():
    pricing.install_prices({FLASH: ModelPrice(0.30, 0.03, 2.50)}, source="t")
    _, steps = _run_turn(_genai(1_000_000, 0))
    call = json.loads(steps[0]["step_detail_json"])["llm_calls"][0]
    assert call["response_model"] is None and call["model"] == FLASH
    assert call["cost_usd"] == pytest.approx(0.30)


def test_unpriced_successor_is_stored_then_repriced_when_a_price_is_added(db_path):
    pricing.install_prices({FLASH: ModelPrice(0.30, 0.03, 2.50)}, source="t")
    turn, steps = _run_turn(_genai(1_000_000, 1_000_000, model_version=SUCCESSOR))
    write_turn(db_path, turn, steps)

    (call,) = _rows(db_path, "SELECT * FROM chatbot_llm_call_analytics")
    assert (call["requested_model"], call["response_model"], call["billed_model"]) == (FLASH, SUCCESSOR, SUCCESSOR)
    assert call["priced"] == 0 and call["cost_usd"] == 0
    conn = sqlite3.connect(db_path)
    assert [m["model"] for m in PricingRepository(conn).unpriced_models()] == [SUCCESSOR]
    conn.close()

    pricing.install_prices({FLASH: ModelPrice(0.30, 0.03, 2.50), SUCCESSOR: ModelPrice(0.50, 0.05, 3.00)}, source="t")
    assert reprice_calls(db_path) == {"calls": 1, "steps": 1, "turns": 1}
    (call,) = _rows(db_path, "SELECT * FROM chatbot_llm_call_analytics")
    assert call["priced"] == 1 and call["cost_usd"] == pytest.approx(3.50)
    assert call["input_per_million"] == 0.50
    (step,) = _rows(db_path, "SELECT * FROM chatbot_step_analytics")
    assert step["priced"] == 1 and step["cost_usd"] == pytest.approx(3.50)
    detail = json.loads(step["step_detail_json"])["llm_calls"][0]
    assert detail["priced"] is True and detail["repriced"] is True
    assert _rows(db_path, "SELECT total_cost_usd FROM chatbot_turn_analytics")[0]["total_cost_usd"] == pytest.approx(3.50)


# --------------------------------------------------------------------------- versions and precedence


def _iso(days_ago: float) -> str:
    return (datetime.now(UTC) - timedelta(days=days_ago)).isoformat()


def test_price_in_effect_at_call_time_is_used():
    pricing.install_price_versions(
        [
            (FLASH, ModelPrice(1.0, 1.0, 1.0, source="seed", effective_from="2024-01-01")),
            (FLASH, ModelPrice(2.0, 2.0, 2.0, source="seed", effective_from=_iso(10))),
        ],
        source="t",
    )
    usage = TokenUsage(input_uncached=1_000_000)
    assert calculate_cost(FLASH, usage, at=_iso(20)).cost_usd == pytest.approx(1.0)
    assert calculate_cost(FLASH, usage, at=_iso(1)).cost_usd == pytest.approx(2.0)


def test_manual_price_beats_catalog_and_seed():
    pricing.install_price_versions(
        [
            (FLASH, ModelPrice(1.0, 1.0, 1.0, source="seed", effective_from="2024-01-01")),
            (FLASH, ModelPrice(3.0, 3.0, 3.0, source="catalog", effective_from=_iso(2))),
            (FLASH, ModelPrice(2.0, 2.0, 2.0, source="manual", effective_from=_iso(5))),
        ],
        source="t",
    )
    assert pricing.current_prices()[FLASH].input_uncached == 2.0


def test_alias_bills_a_new_model_at_an_existing_price():
    pricing.install_price_versions(
        [(FLASH, ModelPrice(0.30, 0.03, 2.50, source="manual"))], aliases={"gemini-flash-next": FLASH}, source="t"
    )
    assert resolve_price("gemini-flash-next")[0] == FLASH


# --------------------------------------------------------------------------- registry table


def test_bundled_seed_file_loads(tmp_path):
    path = str(tmp_path / "seeded.db")
    ensure_analytics_schema(path)  # uses PRICING_SEED_FILE (the bundled default)
    price_registry.load_price_book(path)
    prices = pricing.current_prices()
    assert {"gemini-2.5-flash", "gemini-2.5-pro", "gpt-4o"} <= set(prices)
    assert resolve_price("gemini-2.5-pro", "2026-11-20")[1].has_long_context
    assert resolve_price("gemini-2.5-pro", "2026-12-10")[1].output == 3.75  # 1 Dec 2026 reroute pricing
    # The models gemini-2.5-* are rerouted to must be priced even when the price engine is offline.
    assert resolve_price("gemini-3.8-flash", "2026-12-10")[1].output == 3.75
    assert resolve_price("gemini-3.5-flash-lite", "2026-12-10")[1].input_uncached == 0.3
    assert all(p.source == "seed" for p in prices.values())
    ensure_analytics_schema(path)  # idempotent: no duplicate seed rows
    assert _rows(path, "SELECT COUNT(*) AS n FROM llm_model_prices WHERE model = 'gemini-2.5-flash' AND provider = 'google'")[0]["n"] == 1


def test_add_price_validates(db_path):
    with pytest.raises(price_registry.PriceValidationError):
        price_registry.add_price(db_path, PriceInput(model="", input_per_million=1, cached_input_per_million=None, output_per_million=1))
    with pytest.raises(price_registry.PriceValidationError):
        price_registry.add_price(db_path, PriceInput(model="x", input_per_million=-1, cached_input_per_million=None, output_per_million=1))
    row = price_registry.add_price(db_path, PriceInput(model="GPT-4o", input_per_million=2.5, cached_input_per_million=None, output_per_million=10))
    assert row["model"] == "gpt-4o" and row["provider"] == "openai" and row["cached_input_per_million"] == 2.5


def test_catalog_prices_are_stored_only_when_they_change(db_path):
    prices = {FLASH: ModelPrice(0.30, 0.03, 2.50)}
    assert price_registry.record_catalog_prices(db_path, prices) == 1
    assert price_registry.record_catalog_prices(db_path, prices) == 0
    assert price_registry.record_catalog_prices(db_path, {FLASH: ModelPrice(0.35, 0.03, 2.50)}) == 1


def test_registry_sync_reloads_changes_and_reprices(db_path):
    pricing.clear_prices()
    turn, steps = _run_turn(_genai(1_000_000, 0, model_version=SUCCESSOR))
    write_turn(db_path, turn, steps)
    sync = RegistrySync(db_path, reprice=lambda p: reprice_calls(p)["calls"])
    sync.sync_once(force=True)
    assert _rows(db_path, "SELECT priced FROM chatbot_llm_call_analytics")[0]["priced"] == 0

    # Another worker adds a price; this worker notices on its next sync.
    price_registry.add_price(db_path, PriceInput(
        model=SUCCESSOR, input_per_million=0.5, cached_input_per_million=0.05, output_per_million=3.0,
        effective_from="2024-01-01",
    ))
    assert sync.sync_once() is True
    (call,) = _rows(db_path, "SELECT * FROM chatbot_llm_call_analytics")
    assert call["priced"] == 1 and call["cost_usd"] == pytest.approx(0.5) and call["price_source"] == "manual"
    assert sync.sync_once() is False  # nothing changed


def test_migration_backfills_call_rows_from_legacy_step_json(tmp_path):
    path = str(tmp_path / "legacy.db")
    ensure_analytics_schema(path, seed_file=None)
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE chatbot_llm_call_analytics")
    conn.execute(
        "INSERT INTO chatbot_step_analytics (step_id, turn_id, step_order, step_name, step_status, step_detail_json, created_at) "
        "VALUES ('s1', 't1', 1, 'generate_sql', 'success', ?, '2026-11-01T00:00:00+00:00')",
        (json.dumps({"llm_calls": [{"model": FLASH, "input_tokens_uncached": 10, "output_tokens_answer": 5, "cost_usd": 0, "priced": False}]}),),
    )
    conn.commit()
    conn.close()
    ensure_analytics_schema(path, seed_file=None)
    (call,) = _rows(path, "SELECT * FROM chatbot_llm_call_analytics")
    assert (call["call_id"], call["billed_model"], call["requested_model"], call["provider"]) == ("s1:0", FLASH, FLASH, "google")
    assert call["priced"] == 0 and call["input_tokens_uncached"] == 10


# --------------------------------------------------------------------------- API


def _client(db_path, monkeypatch, *, email="admin@example.com", admins=("admin@example.com",)):
    from app import auth
    from app.routers import analytics as router

    monkeypatch.setattr(router, "settings", dataclasses.replace(router.settings, analytics_admin_emails=list(admins)))

    def repository():
        conn = sqlite3.connect(db_path)
        try:
            yield AnalyticsQueries.on(conn, 240)
        finally:
            conn.close()

    app = FastAPI()
    app.include_router(router.router, prefix="/api/chatbot")
    app.dependency_overrides[router.get_queries] = repository
    app.dependency_overrides[router.get_db_path] = lambda: db_path
    app.dependency_overrides[auth.get_current_user] = lambda: {"email": email}
    return TestClient(app)


PRICE_BODY = {"model": SUCCESSOR, "input_per_million": 0.5, "cached_input_per_million": 0.05,
              "output_per_million": 3.0, "effective_from": "2024-01-01"}


def test_price_writes_need_an_admin(db_path, monkeypatch):
    assert _client(db_path, monkeypatch, admins=()).post(
        "/api/chatbot/analytics/pricing/models", json=PRICE_BODY).status_code == 403
    assert _client(db_path, monkeypatch, email="user@example.com").post(
        "/api/chatbot/analytics/pricing/models", json=PRICE_BODY).status_code == 403


def test_admin_adds_price_and_dashboard_shows_routing(db_path, monkeypatch):
    pricing.install_prices({FLASH: ModelPrice(0.30, 0.03, 2.50)}, source="t")
    turn, steps = _run_turn(
        _genai(1_000_000, 1_000_000, model_version=SUCCESSOR),
        _genai(1_000_000, 0, model_version=FLASH),
    )
    write_turn(db_path, turn, steps)
    client = _client(db_path, monkeypatch)
    # The dashboard's "today" is in ANALYTICS_UTC_OFFSET_MINUTES time, not UTC.
    today = local_today(settings.analytics_utc_offset_minutes).isoformat()
    params = {"start_date": today, "end_date": today}

    status = client.get("/api/chatbot/analytics/pricing/status").json()
    assert status["unpriced_calls"] == 1 and status["unpriced_models"][0]["model"] == SUCCESSOR

    monkeypatch.setattr(price_sync, "_sync", None)
    created = client.post("/api/chatbot/analytics/pricing/models", json=PRICE_BODY)
    assert created.status_code == 201, created.text
    assert created.json()["repriced_calls"] == 1
    assert created.json()["price"]["created_by"] == "admin@example.com"

    routing = client.get("/api/chatbot/analytics/cost/model-routing", params=params).json()
    by_path = {(r["requested_model"], r["response_model"]): r for r in routing["rows"]}
    rerouted = by_path[(FLASH, SUCCESSOR)]
    assert rerouted["rerouted"] is True and rerouted["cost_usd"] == pytest.approx(3.5)
    assert rerouted["current_price"]["output_per_million"] == 3.0
    assert by_path[(FLASH, FLASH)]["rerouted"] is False
    assert routing["rerouted_calls"] == 1 and routing["unpriced_calls"] == 0
    assert f"{FLASH} was served by {SUCCESSOR}" in routing["insight"]

    mix = {r["model"]: r for r in client.get("/api/chatbot/analytics/cost/model-mix", params=params).json()["rows"]}
    assert mix[SUCCESSOR]["requested_models"] == [FLASH] and mix[SUCCESSOR]["provider"] == "google"

    filters = client.get("/api/chatbot/analytics/filters").json()
    assert filters["providers"] == ["All", "google"]
    assert client.get("/api/chatbot/analytics/cost/kpis", params={**params, "provider": "openai"}).status_code == 200
    kpis = client.get("/api/chatbot/analytics/cost/kpis", params=params).json()
    per_conversation = {c["key"]: c for c in kpis["secondary"]}["avg_cost_per_conversation"]
    assert per_conversation["value"] == pytest.approx(3.5 + 0.30) and per_conversation["details"]["conversations"] == 1

    models = {m["model"]: m for m in client.get("/api/chatbot/analytics/pricing/models").json()["models"]}
    assert models[SUCCESSOR]["versions"] == 1 and models[FLASH]["calls"] == 1

    history = client.get(f"/api/chatbot/analytics/pricing/models/{SUCCESSOR}/history").json()
    assert len(history["versions"]) == 1 and history["versions"][0]["source"] == "manual"

    detail = client.get(f"/api/chatbot/analytics/conversations/{turn['turn_id']}").json()
    calls = detail["steps"][0]["calls"]
    assert [(c["requested_model"], c["billed_model"]) for c in calls] == [(FLASH, SUCCESSOR), (FLASH, FLASH)]


def test_force_reprice_needs_a_scope(db_path, monkeypatch):
    client = _client(db_path, monkeypatch)
    assert client.post("/api/chatbot/analytics/pricing/reprice", json={"force": True}).status_code == 422
    assert client.post("/api/chatbot/analytics/pricing/reprice", json={"force": True, "model": FLASH}).status_code == 200


def test_alias_endpoint(db_path, monkeypatch):
    monkeypatch.setattr(price_sync, "_sync", None)
    client = _client(db_path, monkeypatch)
    response = client.put(f"/api/chatbot/analytics/pricing/aliases/{SUCCESSOR}", json={"model": FLASH})
    assert response.status_code == 200 and response.json()["model"] == FLASH
    assert client.delete(f"/api/chatbot/analytics/pricing/aliases/{SUCCESSOR}").status_code == 204
    assert client.delete(f"/api/chatbot/analytics/pricing/aliases/{SUCCESSOR}").status_code == 404
