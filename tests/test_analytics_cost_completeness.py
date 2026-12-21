"""Every Google charge the chatbot causes is recorded and lands in the dashboard totals.

Covers the billed items beyond chat calls (context-cache creation and storage,
embeddings, the background profile refresh), the price rules behind them
(no cross-provider prices, manual price end dates, held catalog changes) and
the /pricing/status health fields. Prices come from the bundled seed file.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage

from app import llm as llm_module
from app.analytics.pricing import registry as price_registry
from app.analytics.pricing.book import ModelPrice, TokenUsage, calculate_cost, cost_for_call
from app.analytics.pricing.registry import PriceInput, add_price, record_catalog_prices
from app.analytics.queries import AnalyticsQueries
from app.analytics.queries.base import AnalyticsFilters, local_today
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import STANDALONE_TURN_ID, settle_cache_storage, write_turn
from app.analytics.tracker import (
    StandaloneStep,
    TurnTelemetryTracker,
    _current_step,
    billable_characters,
    bind_to_current_step,
    record_embedding,
)
from app.config import settings

VERTEX = "google_vertex"
FLASH = "gemini-2.5-flash"
# Bundled seed prices (google_vertex), USD per 1M units.
FLASH_INPUT, FLASH_CACHED, FLASH_OUTPUT, FLASH_STORAGE = 0.30, 0.03, 2.50, 1.00
EMBEDDING_PER_M_CHARS = 0.025
CACHE_TOKENS = 20_000


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "analytics.db")
    ensure_analytics_schema(path)  # bundled default_model_prices.json
    price_registry.load_price_book(path)
    return path


class _Sink:
    def __init__(self):
        self.submits = []

    def submit(self, turn, steps):
        self.submits.append((turn, steps))

    @property
    def turn(self):
        return self.submits[-1][0]

    @property
    def steps(self):
        return self.submits[-1][1]


class _FakeGenAI:
    """Stands in for google.genai.Client: records every request the app makes."""

    def __init__(self, *, refuse_labels=False):
        self.requests = []
        self.caches_created = []
        self.caches_deleted = []
        self.refuse_labels = refuse_labels
        self.models = SimpleNamespace(generate_content=self._generate)
        self.caches = SimpleNamespace(create=self._create_cache, delete=self._delete_cache)

    def _generate(self, *, model, contents, config):
        self.requests.append(config)
        if self.refuse_labels and config.labels:
            raise RuntimeError("400 INVALID_ARGUMENT: labels are not supported in this mode")
        return SimpleNamespace(
            text="ok",
            model_version=model,
            usage_metadata=SimpleNamespace(
                prompt_token_count=CACHE_TOKENS + 500,
                cached_content_token_count=CACHE_TOKENS,
                thoughts_token_count=0,
                candidates_token_count=100,
            ),
        )

    def _create_cache(self, *, model, config):
        self.caches_created.append(model)
        return SimpleNamespace(
            name=f"cachedContents/{len(self.caches_created)}",
            usage_metadata=SimpleNamespace(total_token_count=CACHE_TOKENS),
        )

    def _delete_cache(self, *, name):
        self.caches_deleted.append(name)


def _chat(fake, **kwargs):
    chat = llm_module.DirectGenAIChat(
        model=FLASH,
        api_key="test-key",
        project=None,
        location=None,
        temperature=0,
        request_timeout_s=5,
        retry_attempts=1,
        cache_enabled=True,
        cache_min_chars=100,
        label_tier="fast",
        base_labels={"app": "text2sql-chatbot", "env": "test"},
        **kwargs,
    )
    chat._client = fake
    return chat


def _messages():
    return [SystemMessage(content="static schema " * 50), HumanMessage(content="revenue by month")]


def _tracked(sink, name="generate_sql", **tracker_kwargs):
    tracker = TurnTelemetryTracker(question="revenue by month", writer=sink, **tracker_kwargs)
    step = tracker.start_step(name)
    return tracker, step


def _calls(steps):
    return [c for s in steps for c in json.loads(s["step_detail_json"] or "{}").get("llm_calls", [])]


# --------------------------------------------------------------------------- every Google request has a cost row


def test_every_google_request_of_a_question_is_recorded_and_priced(db):
    fake, sink = _FakeGenAI(), _Sink()
    chat = _chat(fake)
    tracker, step = _tracked(sink, department="Finance & Accounts", work_country="UAE")
    token = _current_step.set(step)
    chat.invoke(_messages())  # creates the cache, then answers from it
    chat.invoke(_messages())  # reuses the cache: no new creation or storage
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})

    calls = _calls(sink.steps)
    kinds = sorted(c["kind"] for c in calls)
    assert kinds == ["cache_create", "cache_storage", "llm", "llm"]
    # One cost row per Google request (2 generate_content + 1 caches.create), plus the storage line.
    assert len(fake.requests) + len(fake.caches_created) == sum(1 for c in calls if c["kind"] != "cache_storage")
    assert all(c["priced"] for c in calls)

    by_kind = {c["kind"]: c for c in calls}
    assert by_kind["cache_create"]["cost_usd"] == pytest.approx(CACHE_TOKENS * FLASH_INPUT / 1e6)
    assert by_kind["cache_storage"]["cost_usd"] == pytest.approx(CACHE_TOKENS * 1.0 * FLASH_STORAGE / 1e6)
    assert by_kind["cache_storage"]["storage_hours"] == pytest.approx(1.0)
    chat_cost = 2 * (500 * FLASH_INPUT + CACHE_TOKENS * FLASH_CACHED + 100 * FLASH_OUTPUT) / 1e6
    assert sink.turn["total_cost_usd"] == pytest.approx(
        chat_cost + by_kind["cache_create"]["cost_usd"] + by_kind["cache_storage"]["cost_usd"]
    )

    labels = fake.requests[0].labels
    assert labels == {
        "app": "text2sql-chatbot",
        "env": "test",
        "model_tier": "fast",
        "step": "generate_sql",
        "department": "finance-accounts",
        "country": "uae",
    }
    assert not any(k in labels for k in ("user", "user_email", "turn_id", "session_id"))


def test_labels_refused_by_the_backend_are_dropped_and_the_request_still_succeeds(db, monkeypatch):
    monkeypatch.setattr(llm_module, "_labels_rejected", threading.Event())
    fake = _FakeGenAI(refuse_labels=True)
    chat = _chat(fake)
    chat._cache_enabled = False
    assert chat.invoke(_messages()).content == "ok"
    assert chat.invoke(_messages()).content == "ok"
    assert [bool(c.labels) for c in fake.requests] == [True, False, False]  # tried once, then never again


def test_shutdown_deletes_caches_and_settles_storage_to_the_real_duration(db):
    fake, sink = _FakeGenAI(), _Sink()
    chat = _chat(fake)
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    chat.invoke(_messages())
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    write_turn(db, sink.turn, sink.steps)
    # Pretend the cache lived 15 minutes before the worker shut down.
    for entry in chat._cache_registry.values():
        entry.created_at -= 15 * 60

    settled = llm_module.delete_context_caches()
    assert fake.caches_deleted == ["cachedContents/1"]
    ((call_id, hours),) = [s for s in settled if s[0] in {c["call_id"] for c in _calls(sink.steps)}]
    assert hours == pytest.approx(0.25, abs=0.01)
    assert settle_cache_storage(db, call_id, hours)

    with sqlite3.connect(db) as conn:
        storage = conn.execute(
            "SELECT cost_usd FROM chatbot_llm_call_analytics WHERE call_id = ?", (call_id,)
        ).fetchone()[0]
        step_cost, total = conn.execute(
            "SELECT s.cost_usd, t.total_cost_usd FROM chatbot_step_analytics s JOIN chatbot_turn_analytics t "
            "USING (turn_id)"
        ).fetchone()
        calls_sum = conn.execute("SELECT SUM(cost_usd) FROM chatbot_llm_call_analytics").fetchone()[0]
    assert storage == pytest.approx(CACHE_TOKENS * hours * FLASH_STORAGE / 1e6)
    assert step_cost == pytest.approx(calls_sum) and total == pytest.approx(calls_sum)
    assert not settle_cache_storage(db, call_id, 2.0)  # never lengthened


# --------------------------------------------------------------------------- embeddings


def test_embedding_is_priced_per_billable_character(db):
    sink = _Sink()
    tracker, step = _tracked(sink, "retrieve_context")
    token = _current_step.set(step)
    record_embedding("text-embedding-005", "revenue by month", 0.1, provider=VERTEX)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})

    (call,) = _calls(sink.steps)
    chars = billable_characters("revenue by month")
    assert chars == 14  # whitespace is not billed
    assert call["kind"] == "embedding" and call["billed_units"] == chars and call["priced"]
    assert call["cost_usd"] == pytest.approx(chars * EMBEDDING_PER_M_CHARS / 1e6)
    assert call["input_tokens_uncached"] == 0 and call["output_tokens_answer"] == 0


def test_embedding_from_retrieval_lands_on_the_retrieve_step(db, monkeypatch):
    from app import vector_store

    class _Embeddings:
        def embed_query(self, text):
            return [0.1, 0.2]

    monkeypatch.setattr(vector_store, "_cached_embeddings", lambda s: _Embeddings())
    monkeypatch.setattr(vector_store, "_qdrant_request", lambda *a, **k: {"result": []})
    cfg = dataclasses.replace(settings, embedding_model="text-embedding-005", use_vertexai=True)
    sink = _Sink()
    tracker, step = _tracked(sink, "retrieve_context")
    token = _current_step.set(step)
    vector_store.retrieve_examples_from_qdrant(cfg, "top partners", 3)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    (call,) = _calls(sink.steps)
    assert call["kind"] == "embedding" and call["provider"] == VERTEX and call["priced"]


def test_admin_ingest_embedding_is_kept_out_of_question_totals(db):
    with StandaloneStep("admin_ingest_example", db):
        record_embedding("text-embedding-005", "a question to store", 0.1, provider=VERTEX)
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT turn_id, call_kind, cost_usd FROM chatbot_llm_call_analytics").fetchall()
    assert rows and rows[0][0] == STANDALONE_TURN_ID and rows[0][1] == "embedding" and rows[0][2] > 0
    with sqlite3.connect(db) as conn:
        totals = AnalyticsQueries.on(conn, 0).cost.cost_totals(_today_filter(0))
    assert totals.cost == 0 and totals.calls == 0


def test_embedding_model_priced_per_token_is_costed_from_estimated_tokens(db):
    # gemini-embedding-001 is billed per token and the embeddings client returns no
    # count: 100 characters -> an estimated 25 tokens at $0.15 per 1M, flagged as estimated.
    result = cost_for_call("gemini-embedding-001", TokenUsage(), None, VERTEX, None, kind="embedding", units=100)
    assert result.priced and result.estimated
    assert result.cost_usd == pytest.approx(25 * 0.15 / 1e6)
    assert result.price_snapshot()["estimated"] is True


# --------------------------------------------------------------------------- background profile refresh


def test_profile_refresh_after_the_turn_finished_still_adds_to_its_total(db):
    sink = _Sink()
    tracker, step = _tracked(sink, "store_history")
    token = _current_step.set(step)

    def refresh():
        from app.analytics.tracker import record_llm_usage

        record_llm_usage(FLASH, TokenUsage(input_uncached=1000, output_answer=200), 0.5, provider=VERTEX)

    job = bind_to_current_step(refresh, kind="profile_refresh")
    _current_step.reset(token)
    tracker.end_step(step, result={})
    first = tracker.finish({})
    assert first["total_cost_usd"] == 0
    latency = first["total_latency_seconds"]

    worker = threading.Thread(target=job)
    worker.start()
    worker.join()

    assert len(sink.submits) == 2  # finished turn re-submitted with the late call
    (call,) = _calls(sink.steps)
    assert call["kind"] == "profile_refresh"
    assert sink.turn["total_cost_usd"] == pytest.approx((1000 * FLASH_INPUT + 200 * FLASH_OUTPUT) / 1e6)
    assert sink.turn["total_latency_seconds"] == latency  # frozen at finish
    assert sink.turn["turn_id"] == first["turn_id"]

    write_turn(db, *sink.submits[0])
    write_turn(db, *sink.submits[1])  # idempotent upsert
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM chatbot_llm_call_analytics").fetchone()[0] == 1


def test_profile_refresh_is_submitted_bound_to_the_store_history_step():
    source = Path("app/graph.py").read_text(encoding="utf-8")
    assert "bind_to_current_step(_refresh_user_profile, kind=KIND_PROFILE_REFRESH)" in source
    assert "_profile_executor.submit(_refresh_user_profile, email)" not in source


# --------------------------------------------------------------------------- dashboard totals


def _today_filter(offset):
    today = local_today(offset)
    return AnalyticsFilters(start_date=today, end_date=today, utc_offset_minutes=offset)


def test_dashboard_totals_include_every_kind_and_count_requests_only(db):
    fake, sink = _FakeGenAI(), _Sink()
    chat = _chat(fake)
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    chat.invoke(_messages())
    record_embedding("text-embedding-005", "revenue by month", 0.1, provider=VERTEX)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    write_turn(db, sink.turn, sink.steps)

    with sqlite3.connect(db) as conn:
        queries = AnalyticsQueries.on(conn, 240)
        totals = queries.cost.cost_totals(_today_filter(240))
        calls_sum = conn.execute("SELECT SUM(cost_usd) FROM chatbot_llm_call_analytics").fetchone()[0]
    assert totals.cost == pytest.approx(calls_sum) == pytest.approx(sink.turn["total_cost_usd"])
    assert totals.calls == 3  # generate, cache create, embedding; storage is not a request


# --------------------------------------------------------------------------- price rules


def test_manual_price_with_an_end_date_hands_back_to_the_catalog(db):
    add_price(
        db,
        PriceInput(
            model=FLASH,
            provider=VERTEX,
            input_per_million=0.10,
            cached_input_per_million=0.01,
            output_per_million=1.0,
            effective_from="2026-01-01",
            effective_to="2026-06-01",
        ),
        source="manual",
    )
    price_registry.load_price_book(db)
    one = TokenUsage(input_uncached=1_000_000)
    assert calculate_cost(FLASH, one, "2026-03-01", provider=VERTEX).cost_usd == pytest.approx(0.10)
    assert calculate_cost(FLASH, one, "2026-07-01", provider=VERTEX).cost_usd == pytest.approx(FLASH_INPUT)
    with pytest.raises(price_registry.PriceValidationError):
        add_price(
            db,
            PriceInput(
                model=FLASH,
                provider=VERTEX,
                input_per_million=1,
                cached_input_per_million=1,
                output_per_million=1,
                effective_from="2026-06-01",
                effective_to="2026-01-01",
            ),
        )


def test_manual_price_overriding_a_newer_catalog_price_is_reported(db):
    add_price(
        db,
        PriceInput(
            model=FLASH,
            provider=VERTEX,
            input_per_million=0.10,
            cached_input_per_million=0.01,
            output_per_million=1.0,
            effective_from="2026-01-01",
        ),
        source="manual",
    )
    record_catalog_prices(db, [(FLASH, ModelPrice(0.32, 0.032, 2.6, provider=VERTEX))])
    with sqlite3.connect(db) as conn:
        behind = price_registry.manual_prices_behind_catalog(conn)
    assert [(r["model"], r["manual_input"], r["catalog_input"]) for r in behind] == [(FLASH, 0.10, 0.32)]


def test_catalog_change_over_25_percent_or_breaking_sanity_is_held(db):
    def held():
        with sqlite3.connect(db) as conn:
            conn.row_factory = sqlite3.Row
            return {(r["model"], r["provider"]): r for r in price_registry.held_catalog_prices(conn)}

    assert record_catalog_prices(db, [(FLASH, ModelPrice(0.45, 0.045, 3.75, provider=VERTEX))], hold_change=0.25) == 0
    assert "moved more than 25%" in held()[(FLASH, VERTEX)]["reason"]
    assert held()[(FLASH, VERTEX)]["proposed"]["input_per_million"] == 0.45
    # cached above input can only be a misread SKU
    assert record_catalog_prices(db, [(FLASH, ModelPrice(0.30, 0.50, 2.50, provider=VERTEX))], hold_change=0.25) == 0
    assert "cached input" in held()[(FLASH, VERTEX)]["reason"]
    # a small move is applied and clears the hold
    assert record_catalog_prices(db, [(FLASH, ModelPrice(0.33, 0.033, 2.75, provider=VERTEX))], hold_change=0.25) == 1
    assert (FLASH, VERTEX) not in held()


def test_seed_storage_rate_reaches_databases_seeded_before_it_existed(tmp_path):
    path = str(tmp_path / "old.db")
    ensure_analytics_schema(path)
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE llm_model_prices SET storage_per_million_hour = NULL")
    ensure_analytics_schema(path)  # next start-up
    with sqlite3.connect(path) as conn:
        rate = conn.execute(
            "SELECT storage_per_million_hour FROM llm_model_prices WHERE model = ? AND provider = ? AND source = 'seed'",
            (FLASH, VERTEX),
        ).fetchone()[0]
    assert rate == FLASH_STORAGE


def test_storage_uses_the_seed_rate_when_the_catalog_price_has_none(db):
    record_catalog_prices(db, [(FLASH, ModelPrice(0.31, 0.031, 2.55, provider=VERTEX))])
    price_registry.load_price_book(db)
    result = cost_for_call(FLASH, TokenUsage(), None, VERTEX, None, kind="cache_storage", units=1_000_000)
    assert result.priced and result.cost_usd == pytest.approx(FLASH_STORAGE)
    assert calculate_cost(FLASH, TokenUsage(input_uncached=1_000_000), provider=VERTEX).cost_usd == pytest.approx(0.31)


def test_old_call_table_gets_the_new_columns(tmp_path):
    path = str(tmp_path / "legacy.db")
    ensure_analytics_schema(path, seed_file=None)
    with sqlite3.connect(path) as conn:  # the table as the previous release created it
        conn.execute("DROP INDEX idx_call_analytics_kind")
        for column in ("call_kind", "billed_units", "unit_price_per_million"):
            conn.execute(f"ALTER TABLE chatbot_llm_call_analytics DROP COLUMN {column}")
        for column in ("effective_to", "storage_per_million_hour", "billing_unit"):
            conn.execute(f"ALTER TABLE llm_model_prices DROP COLUMN {column}")
    ensure_analytics_schema(path)
    with sqlite3.connect(path) as conn:
        calls = {r[1] for r in conn.execute("PRAGMA table_info(chatbot_llm_call_analytics)")}
        prices = {r[1] for r in conn.execute("PRAGMA table_info(llm_model_prices)")}
    assert {"call_kind", "billed_units", "unit_price_per_million"} <= calls
    assert {"effective_to", "storage_per_million_hour", "billing_unit"} <= prices


# --------------------------------------------------------------------------- /pricing/status


def _client(db_path, monkeypatch):
    from app import auth
    from app.routers import analytics as router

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
    app.dependency_overrides[auth.get_current_user] = lambda: {"email": "viewer@example.com"}
    return TestClient(app)


def test_pricing_status_reports_cost_health(db, monkeypatch):
    fake, sink = _FakeGenAI(), _Sink()
    chat = _chat(fake)
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    chat.invoke(_messages())
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    write_turn(db, sink.turn, sink.steps)
    with StandaloneStep("admin_ingest_example", db):
        record_embedding("text-embedding-005", "stored example", 0.1, provider=VERTEX)
    record_catalog_prices(db, [(FLASH, ModelPrice(3.0, 0.3, 25.0, provider=VERTEX))], hold_change=0.25)

    body = _client(db, monkeypatch).get("/api/chatbot/analytics/pricing/status").json()
    # Existing fields unchanged.
    for key in ("loaded", "source", "models", "unpriced_calls", "unpriced_models", "unpriced_steps", "catalog"):
        assert key in body
    assert set(body["cost_by_kind"]) == {"llm", "cache_create", "cache_storage"}
    assert body["cache_cost_by_day"][0]["cost_usd"] > 0
    assert body["outside_totals"]["calls"] == 1 and body["outside_totals"]["cost_usd"] > 0
    assert body["held_catalog_prices"][0]["model"] == FLASH
    assert body["failed_calls_24h"] == 0 and body["non_standard_tier_calls"] == 0
    assert body["manual_prices_behind_catalog"] == []


def test_existing_dashboard_endpoints_keep_their_shape(db, monkeypatch):
    client = _client(db, monkeypatch)
    today = local_today(240).isoformat()
    params = {"start_date": today, "end_date": today}
    expected = {
        "/api/chatbot/analytics/cost/kpis": {"primary", "secondary"},
        "/api/chatbot/analytics/cost/model-mix": {"rows"},
        "/api/chatbot/analytics/cost/model-routing": {"rows", "total_calls", "rerouted_calls", "unpriced_calls"},
    }
    for path, keys in expected.items():
        response = client.get(path, params=params)
        assert response.status_code == 200, path
        assert keys <= set(response.json()), path


def test_failed_calls_in_the_last_day_are_counted(db, monkeypatch):
    sink = _Sink()
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    from app.analytics.tracker import record_llm_failure

    record_llm_failure(FLASH, TimeoutError("deadline exceeded"), 30.0, provider=VERTEX)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    write_turn(db, sink.turn, sink.steps)
    body = _client(db, monkeypatch).get("/api/chatbot/analytics/pricing/status").json()
    assert body["failed_calls_24h"] == 1


def test_cross_provider_price_is_never_borrowed(db):
    # gemini-2.0-flash is seeded for the Gemini API only.
    usage = TokenUsage(input_uncached=1000)
    assert calculate_cost("gemini-2.0-flash", usage, provider="google").priced
    assert not calculate_cost("gemini-2.0-flash", usage, provider=VERTEX).priced


# --------------------------------------------------------------------------- always the latest price


def _catalog_sku(description, unit_price, *, factor=1, base_unit="count", effective=None, history=()):
    """A catalog SKU; ``history`` holds earlier (unit_price, effective) entries of its timeline."""

    def info(price, when):
        units, nanos = int(price), round((price - int(price)) * 1e9)
        entry = {
            "pricingExpression": {
                "baseUnit": base_unit,
                "baseUnitConversionFactor": factor,
                "tieredRates": [
                    {"startUsageAmount": 0, "unitPrice": {"currencyCode": "USD", "units": str(units), "nanos": nanos}}
                ],
            }
        }
        return {**entry, **({"effectiveTime": when} if when else {})}

    return {"description": description, "pricingInfo": [info(p, w) for p, w in history] + [info(unit_price, effective)]}


def _vertex_http(skus, seen=None, refuse_start_time=False):
    def http_get(url, headers):
        if seen is not None:
            seen.append(url)
        if "/services?" in url:
            return {
                "services": [
                    {"name": "services/C7E2-9256-1C43", "serviceId": "C7E2-9256-1C43", "displayName": "Vertex AI"}
                ]
            }
        if refuse_start_time and "startTime=" in url:
            from app.analytics.pricing.catalog import CatalogAccessError

            raise CatalogAccessError("Catalog API HTTP 400: invalid time range")
        return {"skus": skus}

    return http_get


def _flash_skus(input_price, *, effective=None, history=(), storage=None, embedding=None):
    skus = [
        _catalog_sku(
            "Gemini 2.5 Flash GA Text Input - Predictions",
            input_price / 1e6,
            effective=effective,
            history=[(p / 1e6, w) for p, w in history],
        ),
        _catalog_sku("Gemini 2.5 Flash GA Text Output - Predictions", 2.5e-6, effective=effective),
        _catalog_sku("Gemini 2.5 Flash GA Cached Text Input - Predictions", 0.03e-6, effective=effective),
    ]
    if storage is not None:
        skus.append(_catalog_sku("Gemini 2.5 Flash Input Text Caching Storage - Predictions", storage / 1e6))
    if embedding is not None:
        skus.append(_catalog_sku("Embeddings for Text - Predictions", embedding / 1e3, factor=1000 / 1000))
    return skus


def test_catalog_reads_cache_storage_and_embedding_rates(db):
    from app.analytics.pricing import catalog

    prices, _ = catalog.fetch_catalog_prices(
        api_key="k", service_names=["Vertex AI"], http_get=_vertex_http(_flash_skus(0.30, storage=1.2, embedding=0.03))
    )
    by_model = dict(prices)
    assert by_model[FLASH].storage_per_million_hour == pytest.approx(1.2)
    assert by_model["text-embedding-005"].billing_unit == "character"
    assert by_model["text-embedding-005"].input_uncached == pytest.approx(0.03 * 1000)  # per-1k-char unit price

    # A storage value far from the stored rate (an unknown unit) is not used; the seed rate stays.
    record_catalog_prices(db, [(FLASH, dataclasses.replace(by_model[FLASH], storage_per_million_hour=1000.0))])
    price_registry.load_price_book(db)
    storage = cost_for_call(FLASH, TokenUsage(), None, VERTEX, None, kind="cache_storage", units=1_000_000)
    assert storage.cost_usd == pytest.approx(FLASH_STORAGE)
    # A plausible one is used.
    record_catalog_prices(db, [(FLASH, dataclasses.replace(by_model[FLASH], storage_per_million_hour=1.2))])
    price_registry.load_price_book(db)
    storage = cost_for_call(FLASH, TokenUsage(), None, VERTEX, None, kind="cache_storage", units=1_000_000)
    assert storage.cost_usd == pytest.approx(1.2)


def test_embedding_catalog_rate_in_a_wrong_unit_is_held_not_applied(db):
    from app.analytics.pricing import catalog

    def embedding_prices(unit_price):
        prices, _ = catalog.fetch_catalog_prices(
            api_key="k", service_names=["Vertex AI"], http_get=_vertex_http(_flash_skus(0.30, embedding=unit_price))
        )
        return [(m, p) for m, p in prices if m.startswith("text-")]

    # $0.025 per 1k characters read as per character: 1000x the stored rate, a misread.
    assert record_catalog_prices(db, embedding_prices(0.025)) == 0
    # $0.000025 per 1k characters = $0.025 per 1M: matches, stored as the catalog rate.
    assert record_catalog_prices(db, embedding_prices(0.000025)) == 3
    price_registry.load_price_book(db)
    assert cost_for_call(
        "text-embedding-005", TokenUsage(), None, VERTEX, None, kind="embedding", units=1_000_000
    ).cost_usd == pytest.approx(EMBEDDING_PER_M_CHARS)


def test_a_real_price_change_applies_automatically_by_default(db):
    assert settings.pricing_catalog_hold_change == 0
    assert (
        record_catalog_prices(
            db,
            [(FLASH, ModelPrice(0.60, 0.06, 5.0, provider=VERTEX))],
            hold_change=settings.pricing_catalog_hold_change,
        )
        == 1
    )
    price_registry.load_price_book(db)
    assert calculate_cost(FLASH, TokenUsage(input_uncached=1_000_000), provider=VERTEX).cost_usd == pytest.approx(0.60)
    assert settings.pricing_refresh_hours == 6


def test_price_change_found_late_is_dated_when_google_made_it_and_calls_since_are_recosted(db):
    from datetime import UTC, datetime, timedelta

    from app.analytics.pricing import catalog

    now = datetime.now(UTC)
    changed_at = (now - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def turn_at(hours_ago, served=None):
        sink = _Sink()
        tracker, step = _tracked(sink)
        token = _current_step.set(step)
        from app.analytics.tracker import record_llm_usage

        record_llm_usage(FLASH, TokenUsage(input_uncached=1_000_000), 1.0, provider=VERTEX, response_model=served)
        _current_step.reset(token)
        tracker.end_step(step, result={})
        tracker.finish({})
        write_turn(db, sink.turn, sink.steps)
        when = (now - timedelta(hours=hours_ago)).isoformat()
        with sqlite3.connect(db) as conn:
            conn.execute(
                "UPDATE chatbot_llm_call_analytics SET created_at = ? WHERE turn_id = ?", (when, sink.turn["turn_id"])
            )
        return sink.turn["turn_id"]

    # All priced at the old $0.30 when recorded; one answered by a dated build of the model.
    before, after, dated = turn_at(3), turn_at(1), turn_at(1, served="gemini-2.5-flash-001")

    seen = []
    start = catalog.catalog_start_time((now - timedelta(hours=6)).isoformat(), now)
    skus = _flash_skus(0.45, effective=changed_at, history=[(0.30, start)])
    prices, _ = catalog.fetch_catalog_prices(
        api_key="k", service_names=["Vertex AI"], http_get=_vertex_http(skus, seen), start_time=start
    )
    assert any(f"startTime={start.replace(':', '%3A')}" in url for url in seen)
    changes = catalog.apply_catalog_prices(db, prices, max_change=5, hold_change=0)
    assert [(c["model"], c["effective_from"][:16], c["backdated"]) for c in changes] == [(FLASH, changed_at[:16], True)]

    with sqlite3.connect(db) as conn:
        cost = dict(conn.execute("SELECT turn_id, total_cost_usd FROM chatbot_turn_analytics").fetchall())
        calls = dict(conn.execute("SELECT turn_id, cost_usd FROM chatbot_llm_call_analytics").fetchall())
    assert calls[before] == pytest.approx(0.30) and cost[before] == pytest.approx(0.30)  # before the change
    assert calls[after] == pytest.approx(0.45) and cost[after] == pytest.approx(0.45)  # re-costed
    assert calls[dated] == pytest.approx(0.45) and cost[dated] == pytest.approx(0.45)


def test_timeline_read_refused_falls_back_to_latest_prices(db):
    from app.analytics.pricing import catalog

    seen = []
    prices, _ = catalog.fetch_catalog_prices(
        api_key="k",
        service_names=["Vertex AI"],
        start_time="2026-12-15T00:00:00Z",
        http_get=_vertex_http(_flash_skus(0.30, effective="2026-12-15T01:00:00Z"), seen, refuse_start_time=True),
    )
    assert dict(prices)[FLASH].input_uncached == pytest.approx(0.30)
    assert dict(prices)[FLASH].effective_from is None  # undated: stored as "now"
    assert any("startTime=" not in url and "/skus" in url for url in seen)


def test_catalog_start_time_stays_inside_the_los_angeles_month():
    from datetime import UTC, datetime

    from app.analytics.pricing.catalog import catalog_start_time

    now = datetime(2026, 12, 15, 21, 0, tzinfo=UTC)
    assert catalog_start_time(None, now) is None
    assert catalog_start_time("2026-12-15T15:00:00+00:00", now) == "2026-12-15T15:00:00Z"
    # Last read in November: start at 1 Dec 00:00 Los Angeles (08:00 UTC).
    assert catalog_start_time("2026-11-28T00:00:00+00:00", now) == "2026-12-01T08:00:00Z"
    assert catalog_start_time("2026-12-16T00:00:00+00:00", now) is None


def test_last_catalog_read_is_shared_through_the_database(db):
    price_registry.set_state(db, "catalog_last_read_at", "2026-12-15T10:00:00+00:00")
    assert price_registry.get_state(db, "catalog_last_read_at") == "2026-12-15T10:00:00+00:00"


# --------------------------------------------------------------------------- no spend left unrecorded


def test_cache_created_without_a_token_count_is_costed_on_an_estimate(db):
    fake, sink = _FakeGenAI(), _Sink()
    original = fake._create_cache

    def no_usage(*, model, config):
        return SimpleNamespace(name=original(model=model, config=config).name, usage_metadata=None)

    fake.caches = SimpleNamespace(create=no_usage, delete=fake._delete_cache)
    chat = _chat(fake)
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    chat.invoke(_messages())
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    by_kind = {c["kind"]: c for c in _calls(sink.steps)}
    expected_tokens = -(-len(_messages()[0].content) // 4)
    assert by_kind["cache_create"]["input_tokens_cache_write"] == expected_tokens
    assert by_kind["cache_create"]["cost_usd"] > 0 and by_kind["cache_storage"]["cost_usd"] > 0


def test_call_outside_any_question_is_stored_not_dropped(db, monkeypatch):
    from app.analytics import tracker as tracker_mod

    monkeypatch.setattr(tracker_mod, "_standalone_db_path", lambda: db)
    chat = _chat(_FakeGenAI())
    chat.invoke(_messages())  # no tracked step: e.g. a new call site without track_node
    with sqlite3.connect(db) as conn:
        kinds = sorted(
            r[0]
            for r in conn.execute(
                "SELECT call_kind FROM chatbot_llm_call_analytics WHERE turn_id = ? AND step_name = 'unattributed_call'",
                (STANDALONE_TURN_ID,),
            )
        )
        cost = conn.execute(
            "SELECT SUM(cost_usd) FROM chatbot_llm_call_analytics WHERE turn_id = ?", (STANDALONE_TURN_ID,)
        ).fetchone()[0]
    assert kinds == ["cache_create", "cache_storage", "llm"]
    assert cost > 0


def test_regional_endpoint_uses_the_regional_sku_price(db):
    from app.analytics.pricing import catalog

    skus = [
        _catalog_sku("Gemini 3.8 Flash GA Text Input - Predictions", 0.75e-6),
        _catalog_sku("Gemini 3.8 Flash GA Text Input - Predictions - Regional", 0.825e-6),
        _catalog_sku("Gemini 3.8 Flash GA Text Output - Predictions", 3.75e-6),
        _catalog_sku("Gemini 3.8 Flash GA Text Output - Predictions - Regional", 4.125e-6),
    ]

    def input_price():
        prices, _ = catalog.fetch_catalog_prices(api_key="k", service_names=["Vertex AI"], http_get=_vertex_http(skus))
        return dict(prices)["gemini-3.8-flash"].input_uncached

    try:
        assert input_price() == pytest.approx(0.75)  # global endpoint (default, express-mode key)
        catalog.set_regional_endpoint(True)
        assert input_price() == pytest.approx(0.825)  # regional endpoint: 1.1x
    finally:
        catalog.set_regional_endpoint(False)
    assert catalog.uses_regional_endpoint("us-central1", None)
    assert not catalog.uses_regional_endpoint("global", None)
    assert not catalog.uses_regional_endpoint("us-central1", "express-key")
    assert not catalog.uses_regional_endpoint("", None)


def test_gemini_3_vertex_seed_prices_are_dated_and_include_storage(db):
    def rate(when):
        return cost_for_call(
            "gemini-3.8-flash", TokenUsage(input_uncached=1_000_000), when, VERTEX, None
        ).cost_usd

    assert rate("2026-12-16T00:00:00Z") == pytest.approx(0.75)  # introductory price
    assert rate("2027-01-02T00:00:00Z") == pytest.approx(1.50)  # list price from 1 Jan 2027
    for model in ("gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"):
        storage = cost_for_call(model, TokenUsage(), None, VERTEX, None, kind="cache_storage", units=1_000_000)
        assert storage.priced and storage.cost_usd == pytest.approx(1.0)


def test_newly_shipped_backdated_seed_price_recosts_calls_since_it(tmp_path):
    from app.analytics.pricing import sync
    from app.analytics.tracker import record_llm_usage

    seed = json.loads(Path(price_registry.__file__).with_name("default_model_prices.json").read_text())
    old_seed = tmp_path / "old_seed.json"
    old_seed.write_text(
        json.dumps({**seed, "models": [m for m in seed["models"] if m.get("effective_from") != "2026-10-20T00:00:00Z"]})
    )
    new_seed = tmp_path / "new_seed.json"
    new_seed.write_text(json.dumps(seed))
    db_path = str(tmp_path / "analytics.db")

    # Release 1: no December intro price, so a December call costs the $1.50 list price.
    price_registry.take_backdated_seed_prices()
    ensure_analytics_schema(db_path, seed_file=str(old_seed))
    price_registry.take_backdated_seed_prices()  # a fresh database: nothing to re-cost yet
    price_registry.load_price_book(db_path)
    sink = _Sink()
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    record_llm_usage("gemini-3.8-flash", TokenUsage(input_uncached=1_000_000), 1.0, provider=VERTEX)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    write_turn(db_path, sink.turn, sink.steps)
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE chatbot_llm_call_analytics SET created_at = '2026-12-10T00:00:00+00:00'")
    assert _turn_cost(db_path) == pytest.approx(1.50)

    # Release 2 ships the dated intro price: the startup sync re-costs the December call.
    with sqlite3.connect(db_path) as conn:
        price_registry.apply_seed(conn, new_seed)
    price_registry.load_price_book(db_path)
    sync._recost_backdated_seed_prices(db_path)
    assert _turn_cost(db_path) == pytest.approx(0.75)


def _turn_cost(db_path):
    with sqlite3.connect(db_path) as conn:
        return conn.execute("SELECT SUM(cost_usd) FROM chatbot_llm_call_analytics").fetchone()[0]


def test_pricing_status_flags_stale_prices_and_reports_unattributed_spend(db, monkeypatch):
    from datetime import UTC, datetime, timedelta

    from app.analytics import tracker as tracker_mod
    from app.analytics.pricing.catalog import STATE_LAST_READ
    from app.routers import analytics as router

    monkeypatch.setattr(router, "settings", dataclasses.replace(settings, chat_history_db=db, pricing_catalog_enabled=True))
    monkeypatch.setattr(tracker_mod, "_standalone_db_path", lambda: db)
    _chat(_FakeGenAI()).invoke(_messages())  # outside any question
    client = _client(db, monkeypatch)

    body = client.get("/api/chatbot/analytics/pricing/status").json()
    assert body["catalog"]["stale"] is True and body["catalog"]["last_successful_read_at"] is None
    assert body["outside_totals"]["by_step"]["unattributed_call"]["calls"] == 3

    price_registry.set_state(db, STATE_LAST_READ, datetime.now(UTC).isoformat())
    assert client.get("/api/chatbot/analytics/pricing/status").json()["catalog"]["stale"] is False
    price_registry.set_state(db, STATE_LAST_READ, (datetime.now(UTC) - timedelta(days=3)).isoformat())
    assert client.get("/api/chatbot/analytics/pricing/status").json()["catalog"]["stale"] is True


def test_calls_stored_at_zero_cost_with_tokens_are_recosted_on_startup(db):
    # What an older version left behind: tokens stored, marked priced, but $0
    # everywhere (call, step JSON, turn). Startup re-costs them.
    from app.analytics.pricing import sync
    from app.analytics.tracker import record_llm_usage

    sink = _Sink()
    tracker, step = _tracked(sink)
    token = _current_step.set(step)
    record_llm_usage(FLASH, TokenUsage(input_uncached=1_000_000, output_answer=100_000), 1.0, provider=VERTEX)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    write_turn(db, sink.turn, sink.steps)
    expected = 1.0 * FLASH_INPUT + 0.1 * FLASH_OUTPUT
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE chatbot_llm_call_analytics SET cost_usd = 0, input_cost_usd = 0, output_cost_usd = 0")
        conn.execute("UPDATE chatbot_step_analytics SET cost_usd = 0")
        conn.execute("UPDATE chatbot_turn_analytics SET total_cost_usd = 0")

    sync._recost_zero_cost_calls(db)

    with sqlite3.connect(db) as conn:
        call = conn.execute("SELECT cost_usd, priced FROM chatbot_llm_call_analytics").fetchone()
        step_cost = conn.execute("SELECT cost_usd FROM chatbot_step_analytics").fetchone()[0]
        turn_cost = conn.execute("SELECT total_cost_usd FROM chatbot_turn_analytics").fetchone()[0]
    assert call == (pytest.approx(expected), 1)
    assert step_cost == pytest.approx(expected) and turn_cost == pytest.approx(expected)
    # Running it again changes nothing.
    from app.analytics.pricing.repricing import reprice_zero_cost_calls

    assert reprice_zero_cost_calls(db) == 0
