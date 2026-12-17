"""Vertex AI pricing and automatic price updates from Google's Cloud Billing Catalog.

The chatbot calls gemini-2.5 models through Vertex AI, which bills on its own price
list (provider ``google_vertex``), separate from the Gemini Developer API (``google``).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from types import SimpleNamespace

import pytest

from app.analytics.pricing import book as pricing
from app.analytics.pricing import catalog as price_catalog
from app.analytics.pricing import registry as price_registry
from app.analytics.pricing.book import ModelPrice, TokenUsage, calculate_cost
from app.analytics.pricing.registry import PriceInput, add_price, record_catalog_prices
from app.analytics.pricing.repricing import reprice_calls
from app.analytics.providers import normalize_service_tier, read_response
from app.analytics.schema import ensure_analytics_schema
from app.analytics.store import write_turn
from app.analytics.tracker import TurnTelemetryTracker, _current_step, record_llm_response

DEC = "2026-12-10T00:00:00+00:00"
JAN = "2027-01-05T00:00:00+00:00"
SMALL = TokenUsage(input_uncached=100_000, output_answer=100_000)  # under the 200k tier
VERTEX = "google_vertex"


@pytest.fixture(autouse=True)
def _empty_book():
    pricing.clear_prices()
    yield
    pricing.clear_prices()


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "analytics.db")
    ensure_analytics_schema(path, seed_file=None)
    return path


@pytest.fixture
def seeded(tmp_path):
    path = str(tmp_path / "seeded.db")
    ensure_analytics_schema(path)  # bundled default_model_prices.json
    price_registry.load_price_book(path)
    return path


def _rows(db_path, sql, params=()):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, params)]
    finally:
        conn.close()


# --------------------------------------------------------------------------- Vertex vs Gemini API prices


def test_vertex_calls_use_vertex_prices_not_the_gemini_api_reroute(seeded):
    """The Gemini API bills gemini-2.5-pro at 3.8 Flash rates from 1 Dec 2026; Vertex AI does not."""
    vertex = calculate_cost("gemini-2.5-pro", SMALL, DEC, provider=VERTEX)
    api = calculate_cost("gemini-2.5-pro", SMALL, DEC, provider="google")
    assert vertex.cost_usd == pytest.approx(0.125 + 1.0)
    assert (vertex.price.provider, vertex.price.source) == (VERTEX, "seed")
    assert api.cost_usd == pytest.approx(0.075 + 0.375) and api.price.provider == "google"
    assert calculate_cost("gemini-2.5-pro", SMALL, JAN, provider=VERTEX).cost_usd == pytest.approx(1.125)
    flash = calculate_cost("gemini-2.5-flash", TokenUsage(input_uncached=1_000_000, output_answer=1_000_000), DEC,
                           provider=VERTEX)
    assert flash.cost_usd == pytest.approx(0.30 + 2.50)


def test_vertex_long_context_uses_vertex_tier(seeded):
    usage = TokenUsage(input_uncached=250_000, output_answer=1_000)
    expected = (250_000 * 2.5 + 1_000 * 15.0) / 1_000_000
    assert calculate_cost("gemini-2.5-pro", usage, DEC, provider=VERTEX).cost_usd == pytest.approx(expected)


def test_seed_keeps_both_platforms_prices_for_the_same_model(seeded):
    providers = {r["provider"] for r in _rows(seeded, "SELECT provider FROM llm_model_prices WHERE model = 'gemini-2.5-pro'")}
    assert providers == {"google", VERTEX}


def test_a_dated_price_change_applies_from_its_date_only(db_path):
    """How a Google price change is applied by hand: a new dated version; past calls keep their price."""
    base = dict(model="gemini-2.5-pro", provider=VERTEX, cached_input_per_million=0.125)
    add_price(db_path, PriceInput(input_per_million=1.25, output_per_million=10.0, effective_from="2025-06-17", **base))
    add_price(db_path, PriceInput(input_per_million=2.0, output_per_million=12.0, effective_from="2027-02-01", **base))
    price_registry.load_price_book(db_path)
    assert calculate_cost("gemini-2.5-pro", SMALL, JAN, provider=VERTEX).cost_usd == pytest.approx(1.125)
    assert calculate_cost("gemini-2.5-pro", SMALL, "2027-02-02T00:00:00+00:00", provider=VERTEX).cost_usd == pytest.approx(1.4)


def test_vertex_call_is_never_priced_with_another_providers_price(db_path):
    """Borrowing the Gemini API price for a Vertex call would be confidently wrong: stay unpriced."""
    add_price(db_path, PriceInput(model="gemini-9-flash", provider="google", input_per_million=0.75,
                                  cached_input_per_million=0.075, output_per_million=3.75, effective_from="2026-01-01"))
    price_registry.load_price_book(db_path)
    assert not calculate_cost("gemini-9-flash", SMALL, DEC, provider=VERTEX).priced
    assert calculate_cost("gemini-9-flash", SMALL, DEC, provider="google").priced


# --------------------------------------------------------------------------- automatic updates (catalog)


def _sku(description, nanos, factor=1):
    return {
        "description": description,
        "pricingInfo": [{"pricingExpression": {
            "baseUnit": "count", "baseUnitConversionFactor": factor,
            "tieredRates": [{"startUsageAmount": 0, "unitPrice": {"currencyCode": "USD", "units": "0", "nanos": nanos}}],
        }}],
    }


VERTEX_SKUS = [  # descriptions as the Vertex AI billing service names them
    _sku("Gemini 2.5 Pro Text Input - Predictions", 1250),
    _sku("Gemini 2.5 Pro Text Input (Long) - Predictions", 2500),
    _sku("Gemini 2.5 Pro Text Output - Predictions", 10000),
    _sku("Gemini 2.5 Pro Text Output (Long) - Predictions", 15000),
    _sku("Gemini 2.5 Pro Cached Text Input - Predictions", 125),
    _sku("Gemini 2.5 Pro Text Input - Batch Predictions", 625),  # batch: ignored
    _sku("Gemini 2.5 Flash Text Input - Predictions", 300),
    _sku("Gemini 2.5 Flash Text Output - Predictions", 2500),
    _sku("Gemini 2.5 Flash Cached Text Input - Predictions", 30),
    _sku("Gemini 2.5 Flash Image Output - Predictions", 30000),  # not text: ignored
]


def _catalog(services, skus_by_service):
    calls = []

    def http_get(url, headers):
        calls.append(url)
        if "/services?" in url:
            return {"services": services}
        for name, skus in skus_by_service.items():
            if f"{name}/skus" in url:
                return {"skus": skus}
        return {"skus": []}

    return http_get, calls


def test_vertex_service_prices_are_stored_as_google_vertex():
    http_get, calls = _catalog(
        [{"name": "services/C7E2-9256-1C43", "serviceId": "C7E2-9256-1C43", "displayName": "Vertex AI"},
         {"name": "services/AEFD-7695-64FA", "serviceId": "AEFD-7695-64FA", "displayName": "Gemini API"}],
        {"services/C7E2-9256-1C43": VERTEX_SKUS},
    )
    prices, source = price_catalog.fetch_catalog_prices(api_key="k", service_names=["Vertex AI"], http_get=http_get)
    by_model = dict(prices)
    assert source == "Cloud Billing Catalog: Vertex AI"
    pro = by_model["gemini-2.5-pro"]
    assert pro.provider == VERTEX and pro.source == "catalog"
    assert (pro.input_uncached, pro.input_cached, pro.output) == pytest.approx((1.25, 0.125, 10.0))
    assert (pro.long_input_uncached, pro.long_output) == pytest.approx((2.5, 15.0))
    assert dict(prices)["gemini-2.5-flash"].input_cached == pytest.approx(0.03)
    assert not any("AEFD-7695-64FA/skus" in u for u in calls)  # Gemini API not requested


def test_renamed_vertex_service_is_still_found_by_id():
    http_get, _ = _catalog(
        [{"name": "services/C7E2-9256-1C43", "serviceId": "C7E2-9256-1C43", "displayName": "Gemini Enterprise Agent Platform"}],
        {"services/C7E2-9256-1C43": VERTEX_SKUS},
    )
    prices, _ = price_catalog.fetch_catalog_prices(api_key="k", service_names=["Vertex AI"], http_get=http_get)
    assert {p.provider for _, p in prices} == {VERTEX}


def test_catalog_change_is_stored_once_as_a_new_version_and_logged(db_path, caplog):
    first = [("gemini-2.5-pro", ModelPrice(1.25, 0.125, 10.0, provider=VERTEX))]
    assert record_catalog_prices(db_path, first) == 1
    assert record_catalog_prices(db_path, first) == 0  # unchanged: nothing stored
    with caplog.at_level(logging.WARNING, logger="app.analytics.pricing.registry"):
        assert record_catalog_prices(db_path, [("gemini-2.5-pro", ModelPrice(1.5, 0.15, 12.0, provider=VERTEX))]) == 1
    assert "Google changed the google_vertex price of gemini-2.5-pro" in caplog.text
    rows = _rows(db_path, "SELECT provider, output_per_million FROM llm_model_prices WHERE source='catalog' ORDER BY price_id")
    assert rows == [{"provider": VERTEX, "output_per_million": 10.0}, {"provider": VERTEX, "output_per_million": 12.0}]
    # The same model on the Gemini API is tracked separately.
    assert record_catalog_prices(db_path, [("gemini-2.5-pro", ModelPrice(0.75, 0.075, 3.75, provider="google"))]) == 1


def test_catalog_price_overrides_seed_and_manual_overrides_catalog(seeded):
    record_catalog_prices(seeded, [("gemini-2.5-pro", ModelPrice(1.5, 0.15, 12.0, provider=VERTEX))])
    price_registry.load_price_book(seeded)
    now = calculate_cost("gemini-2.5-pro", SMALL, provider=VERTEX)
    assert now.price.source == "catalog" and now.cost_usd == pytest.approx(0.15 + 1.2)
    assert calculate_cost("gemini-2.5-pro", SMALL, DEC, provider=VERTEX).price.source == "seed"  # before the change
    add_price(seeded, PriceInput(model="gemini-2.5-pro", provider=VERTEX, input_per_million=1.0,
                                 cached_input_per_million=0.1, output_per_million=8.0, effective_from="2026-01-01"))
    price_registry.load_price_book(seeded)
    assert calculate_cost("gemini-2.5-pro", SMALL, provider=VERTEX).price.source == "manual"


def test_missing_credentials_warn_once_and_wait_the_full_interval(caplog):
    def fetch():
        raise price_catalog.CatalogAccessError("Catalog API HTTP 403: API not enabled")

    refresher = price_catalog.PriceRefresher(fetch=fetch, refresh_seconds=3600)
    with caplog.at_level(logging.DEBUG, logger="app.analytics.pricing.catalog"):
        assert refresher.refresh_once() is False
        assert refresher.refresh_once() is False
    assert refresher.last_failure_permanent
    assert caplog.text.count("cannot read Google's price catalog yet") == 1


def test_http_auth_errors_are_permanent():
    assert price_catalog.CatalogAccessError.permanent and not price_catalog.CatalogError.permanent


# --------------------------------------------------------------------------- what a call records


class _Sink:
    def submit(self, turn, steps):
        self.turn, self.steps = turn, steps


def _genai(prompt, answer, model_version=None, traffic_type=None, tool_use=0):
    return SimpleNamespace(
        model_version=model_version,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt, cached_content_token_count=0, thoughts_token_count=0,
            candidates_token_count=answer, tool_use_prompt_token_count=tool_use, traffic_type=traffic_type,
        ),
    )


def _turn(*responses, requested="gemini-2.5-pro"):
    sink = _Sink()
    tracker = TurnTelemetryTracker(question="q", writer=sink)
    step = tracker.start_step("generate_sql")
    token = _current_step.set(step)
    for response in responses:
        record_llm_response(requested, response, 0.2, provider=VERTEX)
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    return sink.turn, sink.steps


def test_vertex_call_records_provider_price_and_cost(seeded):
    _, steps = _turn(_genai(100_000, 1_000, model_version="gemini-2.5-pro", traffic_type="ON_DEMAND"))
    call = json.loads(steps[0]["step_detail_json"])["llm_calls"][0]
    assert call["provider"] == VERTEX and call["priced"] is True and call["rerouted"] is False
    assert call["cost_usd"] == pytest.approx((100_000 * 1.25 + 1_000 * 10.0) / 1e6)


def test_provisioned_throughput_calls_cost_nothing_and_are_not_repriced(seeded, db_path):
    turn, steps = _turn(_genai(1_000_000, 1_000_000, model_version="gemini-2.5-pro", traffic_type="PROVISIONED_THROUGHPUT"))
    call = json.loads(steps[0]["step_detail_json"])["llm_calls"][0]
    assert call["service_tier"] == "provisioned" and call["priced"] is True and call["cost_usd"] == 0
    write_turn(db_path, turn, steps)
    assert reprice_calls(db_path, force=True, model="gemini-2.5-pro")["calls"] == 0


def test_gemini_tool_use_tokens_count_as_input():
    info = read_response(_genai(100, 5, model_version="gemini-2.5-flash", traffic_type="ON_DEMAND", tool_use=40))
    assert info.usage.input_uncached == 140 and info.service_tier == "standard"


@pytest.mark.parametrize(
    "service_tier, traffic_type, expected",
    [
        (None, "ON_DEMAND_FLEX", "flex"),
        ("standard", "PROVISIONED_THROUGHPUT", "provisioned"),
        ("priority", None, "priority"),
        ("default", None, "standard"),
        ("auto", None, None),
        (None, "ON_DEMAND", "standard"),
        (None, None, None),
    ],
)
def test_normalize_service_tier(service_tier, traffic_type, expected):
    assert normalize_service_tier(service_tier, traffic_type) == expected


def test_misread_catalog_price_is_not_stored(seeded, caplog):
    """A reworded SKU parsing to 10x the price must not skew every cost."""
    with caplog.at_level(logging.ERROR, logger="app.analytics.pricing.registry"):
        stored = record_catalog_prices(seeded, [("gemini-2.5-pro", ModelPrice(1.25, 0.125, 100.0, provider=VERTEX))])
    assert stored == 0 and "held catalog price for google_vertex gemini-2.5-pro" in caplog.text
    # A real-sized change (here +20%) is stored; the check can be turned off.
    assert record_catalog_prices(seeded, [("gemini-2.5-pro", ModelPrice(1.5, 0.15, 12.0, provider=VERTEX))]) == 1
    assert record_catalog_prices(
        seeded, [("gemini-2.5-pro", ModelPrice(15.0, 1.5, 120.0, provider=VERTEX))], max_change=0
    ) == 1


def test_api_key_is_sent_in_a_header_not_the_url():
    seen = []

    def http_get(url, headers):
        seen.append((url, dict(headers)))
        if "/services?" in url:
            return {"services": [{"name": "services/C7E2-9256-1C43", "serviceId": "C7E2-9256-1C43", "displayName": "Vertex AI"}]}
        return {"skus": VERTEX_SKUS}

    price_catalog.fetch_catalog_prices(api_key="secret-key", service_names=["Vertex AI"], http_get=http_get)
    assert all("secret-key" not in url and headers.get("X-Goog-Api-Key") == "secret-key" for url, headers in seen)


# --------------------------------------------------------------------------- real Vertex AI catalog shapes
# Descriptions and prices below are copied from the live Vertex AI billing service (Dec 2026).

REAL_VERTEX_SKUS = [
    # Pre-GA preview SKUs are still listed next to the GA ones, at different prices.
    _sku(" Gemini 2.5 Flash Text Input - Predictions", 150),
    _sku(" Gemini 2.5 Flash Text Output - Predictions", 600),
    _sku(" Gemini 2.5 Flash Thinking Text Output - Predictions", 3500),
    _sku(" Gemini 2.5 Flash Input Text Caching", 37),
    _sku(" Gemini 2.5 Flash GA Text Input - Predictions", 300),
    _sku(" Gemini 2.5 Flash GA Text Output - Predictions", 2500),
    _sku(" Gemini 2.5 Flash GA Thinking Text Output - Predictions", 2500),
    _sku(" Gemini 2.5 Flash GA Input Text Caching", 30),
    _sku(" Gemini 2.5 Flash GA Text Input Priority (Long) - Predictions", 540),
    _sku(" Gemini 2.5 Pro Text Input - Predictions", 1250),
    _sku(" Gemini 2.5 Pro Text Input (Long) - Predictions", 2500),
    _sku(" Gemini 2.5 Pro Text Output - Predictions", 10000),
    _sku(" Gemini 2.5 Pro Text Output (Long) - Predictions", 15000),
    _sku(" Gemini 2.5 Pro Thinking Text Output - Predictions", 10000),
    _sku(" Gemini 2.5 Pro Input Text Caching", 125),
    _sku(" Gemini 2.5 Pro Input Text Caching (Long)", 250),
    _sku(" Gemini 2.5 Pro Input Text Caching Storage", 4500),
    _sku(" Gemini 2.5 Pro Text Input Priority - Predictions", 2250),
    # Gemini 3+: off-peak / deferred / regional / special-product variants side by side.
    _sku("Gemini 3.8 Flash Global Text Input - Deferred Predictions", 750),
    _sku("Gemini 3.8 Flash Global Text Input - Off-Peak Predictions", 750),
    _sku("Gemini 3.8 Flash Regional Text Input - Predictions", 1650),
    _sku("Gemini 3.8 Flash Global Text Input - Predictions", 1500),
    _sku("Gemini 3.8 Flash Global Text Input Caching", 150),
    _sku("Gemini 3.8 Flash Regional Text Output - Predictions", 8250),
    _sku("Gemini 3.8 Flash Global Text Output - Predictions", 7500),
    _sku("Gemini 3.8 Flash Cyber Global Text Input - Offpeak Predictions", 750),
    _sku("CodeMender Gemini 3.8 Flash Global Text Output", 7500),
    _sku("CodeMender Gemini 3.1 Pro Global Text Input", 2000),
]


def _real_prices():
    return price_catalog.build_model_prices([p for p in map(price_catalog.parse_sku, REAL_VERTEX_SKUS) if p])


def test_ga_skus_win_over_preview_skus_still_listed():
    flash = _real_prices()["gemini-2.5-flash"]
    assert (flash.input_uncached, flash.input_cached, flash.output) == pytest.approx((0.30, 0.03, 2.50))


def test_real_25_pro_skus_match_the_bundled_vertex_price():
    pro = _real_prices()["gemini-2.5-pro"]
    assert (pro.input_uncached, pro.input_cached, pro.output) == pytest.approx((1.25, 0.125, 10.0))
    assert (pro.long_input_uncached, pro.long_input_cached, pro.long_output) == pytest.approx((2.5, 0.25, 15.0))


def test_global_standard_price_wins_over_offpeak_deferred_regional_and_special_products():
    prices = _real_prices()
    flash = prices["gemini-3.8-flash"]
    assert (flash.input_uncached, flash.input_cached, flash.output) == pytest.approx((1.5, 0.15, 7.5))
    assert "gemini-3.1-pro" not in prices  # only CodeMender SKUs: a different product


def test_only_the_vertex_ai_service_is_read_not_similarly_named_ones():
    services = [
        {"name": "services/3AFC-B84F-8D20", "serviceId": "3AFC-B84F-8D20", "displayName": "Partner product and Vertex AI"},
        {"name": "services/74B1-77CF-C302", "serviceId": "74B1-77CF-C302", "displayName": "Vertex AI Search"},
        {"name": "services/C7E2-9256-1C43", "serviceId": "C7E2-9256-1C43", "displayName": "Vertex AI"},
        {"name": "services/E5FE-878F-FECE", "serviceId": "E5FE-878F-FECE", "displayName": "Vertex AI Vision"},
    ]
    http_get, calls = _catalog(services, {"services/C7E2-9256-1C43": REAL_VERTEX_SKUS})
    _, source = price_catalog.fetch_catalog_prices(api_key="k", service_names=["Vertex AI"], http_get=http_get)
    assert source == "Cloud Billing Catalog: Vertex AI"
    assert [u for u in calls if "/skus" in u] and all("C7E2-9256-1C43/skus" in u for u in calls if "/skus" in u)


# --------------------------------------------------------------------------- key added after deployment


def test_key_is_read_fresh_from_key_file_then_env_file(tmp_path, monkeypatch):
    import dataclasses

    from app import config

    key_file, env_file = tmp_path / "pricing_catalog_api_key", tmp_path / ".env"
    monkeypatch.setattr(config, "settings", dataclasses.replace(
        config.settings, pricing_catalog_api_key_file=str(key_file), pricing_catalog_api_key=""
    ))
    monkeypatch.setenv("APP_ENV_FILE", str(env_file))
    assert price_catalog.resolve_api_key() is None
    env_file.write_text("OTHER=1\nexport PRICING_CATALOG_API_KEY='from-env-file'  # billing\n")
    assert price_catalog.resolve_api_key() == "from-env-file"  # no restart needed
    key_file.write_text("from-key-file\n")
    assert price_catalog.resolve_api_key() == "from-key-file"


def test_refresher_fetches_as_soon_as_a_key_appears():
    import threading
    import time as _time

    key = {"value": None}
    fetched = threading.Event()

    def fetch():
        if not key["value"]:
            raise price_catalog.CatalogAccessError("no key")
        fetched.set()
        return [], "test"

    refresher = price_catalog.PriceRefresher(
        fetch=fetch, refresh_seconds=3600, access_retry_seconds=3600, tick_seconds=0.05,
        key_source=lambda: key["value"], on_prices=lambda prices, source: None,
    )
    refresher.start()
    try:
        _time.sleep(0.2)
        assert not fetched.is_set()  # no key: waits (an hour) instead of hammering the API
        key["value"] = "new-key"
        assert fetched.wait(2)  # picked up at the next tick, not after the hour
    finally:
        refresher.stop()
