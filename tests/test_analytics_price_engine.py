"""The genai-prices price engine: dated prices, tiers, precedence, tiers from responses.

These tests use the price data bundled with the pinned genai-prices version
(requirements.txt), so they are deterministic and need no network.
"""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.analytics import price_engine, pricing
from app.analytics.price_registry import PriceInput, RegistrySync, add_price
from app.analytics.pricing import ModelPrice, TokenUsage, calculate_cost
from app.analytics.providers import normalize_service_tier, read_response
from app.analytics.repricing import reprice_calls
from app.analytics.store import ensure_analytics_schema, write_turn
from app.analytics.tracker import TurnTelemetryTracker, _current_step, record_llm_response

NOV = "2026-11-20T00:00:00+00:00"
DEC = "2026-12-10T00:00:00+00:00"
JAN = "2027-01-05T00:00:00+00:00"
MTOK = TokenUsage(input_uncached=1_000_000, output_answer=1_000_000)


@pytest.fixture
def engine():
    pricing.clear_prices()
    assert price_engine.install(refresh_hours=0)
    yield
    price_engine.uninstall()


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "analytics.db")
    ensure_analytics_schema(path, seed_file=None)
    return path


def _cost(model, usage=MTOK, at=None, **kw):
    return calculate_cost(model, usage, at, **kw)


# --------------------------------------------------------------------------- prices


def test_gemini_25_pro_follows_the_december_reroute_prices(engine):
    assert _cost("gemini-2.5-pro", TokenUsage(input_uncached=100_000, output_answer=100_000), NOV).cost_usd == pytest.approx(0.125 + 1.0)
    dec = _cost("gemini-2.5-pro", at=DEC, provider="google")
    assert (dec.cost_usd, dec.rates) == (pytest.approx(0.75 + 3.75), (0.75, 0.075, 3.75))
    assert _cost("gemini-2.5-pro", at=JAN).cost_usd == pytest.approx(1.5 + 7.5)
    assert dec.price.source.startswith("genai-prices@")


def test_long_context_bills_the_whole_prompt_at_the_higher_rate(engine):
    usage = TokenUsage(input_uncached=800_000, input_cached=200_000, output_thinking=100_000, output_answer=900_000)
    result = _cost("gemini-2.5-pro", usage, NOV, provider="google")
    assert result.cost_usd == pytest.approx(800_000 * 2.5e-6 + 200_000 * 0.25e-6 + 1_000_000 * 15e-6)
    assert result.cached_input_cost_usd == pytest.approx(0.05)
    parts = result.input_cost_usd + result.cached_input_cost_usd + result.cache_write_cost_usd + result.output_cost_usd
    assert parts == pytest.approx(result.cost_usd)


@pytest.mark.parametrize(
    "model, provider, key",
    [
        ("gemini-2.5-flash-001", "google", "gemini-2.5-flash"),
        ("gemini-3.8-flash", "google", "gemini-3.8-flash"),
        ("gpt-4o-2024-08-06", "openai", "gpt-4o"),
        ("us.anthropic.claude-3-5-sonnet-20240620-v1:0", "aws_bedrock", "regional.anthropic.claude-3-5-sonnet-20240620-v1:0"),
    ],
)
def test_engine_matches_provider_model_ids(engine, model, provider, key):
    result = _cost(model, provider=provider)
    assert result.priced and result.price_key == key


def test_unknown_model_stays_unpriced(engine):
    assert _cost("totally-new-model-x").priced is False


def test_manual_price_beats_engine_and_engine_beats_seed(engine):
    pricing.install_price_versions([("gemini-2.5-flash", ModelPrice(9, 9, 9, source="seed"))], source="t")
    assert _cost("gemini-2.5-flash", TokenUsage(input_uncached=1_000_000)).cost_usd == pytest.approx(0.30)
    pricing.install_price_versions([("gemini-2.5-flash", ModelPrice(9, 9, 9, source="manual"))], source="t")
    assert _cost("gemini-2.5-flash", TokenUsage(input_uncached=1_000_000)).cost_usd == pytest.approx(9.0)


def test_seed_is_the_offline_fallback_when_engine_is_off():
    pricing.install_price_versions([("gemini-2.5-flash", ModelPrice(0.3, 0.03, 2.5, source="seed"))], source="t")
    assert _cost("gemini-2.5-flash", TokenUsage(input_uncached=1_000_000)).price.source == "seed"


def test_service_tier_selects_tier_rates(engine):
    standard = _cost("gpt-4o", TokenUsage(input_uncached=1_000_000), provider="openai")
    priority = _cost("gpt-4o", TokenUsage(input_uncached=1_000_000), provider="openai", context={"service_tier": "priority"})
    assert priority.cost_usd > standard.cost_usd


# --------------------------------------------------------------------------- tiers from responses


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


def test_gemini_tool_use_tokens_count_as_input():
    response = SimpleNamespace(
        model_version="gemini-2.5-flash",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100, cached_content_token_count=0, thoughts_token_count=0,
            candidates_token_count=5, tool_use_prompt_token_count=40, traffic_type="ON_DEMAND",
        ),
    )
    info = read_response(response)
    assert info.usage.input_uncached == 140 and info.service_tier == "standard"


class _Sink:
    def submit(self, turn, steps):
        self.turn, self.steps = turn, steps


def _turn(*responses, requested="gemini-2.5-pro"):
    sink = _Sink()
    tracker = TurnTelemetryTracker(question="q", writer=sink)
    step = tracker.start_step("generate_sql")
    token = _current_step.set(step)
    for response in responses:
        record_llm_response(requested, response, 0.2, provider="google")
    _current_step.reset(token)
    tracker.end_step(step, result={})
    tracker.finish({})
    return sink.turn, sink.steps


def _genai(prompt, answer, model_version=None, traffic_type=None):
    return SimpleNamespace(
        model_version=model_version,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt, cached_content_token_count=0, thoughts_token_count=0,
            candidates_token_count=answer, traffic_type=traffic_type,
        ),
    )


def test_rerouted_call_is_priced_by_engine_on_the_answering_model(engine):
    _, steps = _turn(_genai(1_000_000, 1_000_000, model_version="gemini-3.8-flash"))
    call = json.loads(steps[0]["step_detail_json"])["llm_calls"][0]
    assert (call["requested_model"], call["model"], call["rerouted"]) == ("gemini-2.5-pro", "gemini-3.8-flash", True)
    assert call["priced"] is True and call["price"]["source"].startswith("genai-prices@")
    assert call["cost_usd"] > 0


def test_provisioned_throughput_calls_cost_nothing_and_are_not_repriced(engine, db_path):
    turn, steps = _turn(_genai(1_000_000, 1_000_000, model_version="gemini-2.5-pro", traffic_type="PROVISIONED_THROUGHPUT"))
    call = json.loads(steps[0]["step_detail_json"])["llm_calls"][0]
    assert call["service_tier"] == "provisioned" and call["priced"] is True and call["cost_usd"] == 0
    assert call["price"] == {"source": "provisioned_throughput"}
    write_turn(db_path, turn, steps)
    assert reprice_calls(db_path, force=True, model="gemini-2.5-pro")["calls"] == 0


def test_engine_reprices_calls_recorded_while_it_was_off(db_path):
    pricing.clear_prices()
    turn, steps = _turn(_genai(1_000_000, 0, model_version="gemini-2.5-flash"))
    write_turn(db_path, turn, steps)
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT priced FROM chatbot_llm_call_analytics").fetchone()[0] == 0
    conn.close()

    price_engine.install(refresh_hours=0)
    try:
        RegistrySync(db_path, reprice=lambda p: reprice_calls(p)["calls"]).sync_once(force=True)
    finally:
        price_engine.uninstall()
    conn = sqlite3.connect(db_path)
    priced, cost, source = conn.execute(
        "SELECT priced, cost_usd, price_source FROM chatbot_llm_call_analytics"
    ).fetchone()
    conn.close()
    assert priced == 1 and cost == pytest.approx(0.30) and source.startswith("genai-prices@")


def test_manual_price_added_later_wins_for_later_calls(engine, db_path):
    add_price(db_path, PriceInput(
        model="gemini-2.5-flash", input_per_million=0.2, cached_input_per_million=0.02, output_per_million=2.0,
        effective_from="2024-01-01",
    ))
    RegistrySync(db_path).sync_once(force=True)
    assert _cost("gemini-2.5-flash", TokenUsage(input_uncached=1_000_000)).cost_usd == pytest.approx(0.2)


def test_status_reports_engine(engine):
    status = pricing.price_status()["engine"]
    assert status["enabled"] is True and status["version"]
