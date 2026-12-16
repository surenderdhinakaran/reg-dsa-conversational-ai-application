"""Tests for chatbot usage analytics: pricing, token parsing, the per-turn tracker,
the SQLite schema/writer, and the rule that telemetry never breaks a chat turn."""

from __future__ import annotations

import json
import sqlite3
import uuid
from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langgraph.graph import END, StateGraph

from app.analytics import tracker as tracker_mod
from app.analytics.pricing import book as pricing
from app.analytics.pricing.book import TokenUsage, calculate_cost, resolve_price
from app.analytics.providers import usage_from_genai, usage_from_langchain
from app.analytics.schema import STEP_COLUMNS, TURN_COLUMNS, ensure_analytics_schema
from app.analytics.tracker import (
    CONFIG_KEY,
    TurnTelemetryTracker,
    build_usage_callback,
    record_llm_response,
    record_llm_usage,
    track_node,
)
from app.analytics.writer import AnalyticsWriter


def _genai_response(prompt: int, cached: int = 0, thoughts: int = 0, answer: int = 0) -> Any:
    return SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt,
            cached_content_token_count=cached,
            thoughts_token_count=thoughts,
            candidates_token_count=answer,
            total_token_count=prompt + thoughts + answer,
        )
    )


class _ListWriter:
    """In-memory stand-in for AnalyticsWriter."""

    def __init__(self) -> None:
        self.records: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    def submit(self, turn: dict[str, Any], steps: list[dict[str, Any]]) -> bool:
        self.records.append((turn, steps))
        return True


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / f"analytics-{uuid.uuid4().hex}.db")


# --------------------------------------------------------------------------- pricing


def test_flash_cost_uses_list_prices_per_million_tokens():
    usage = TokenUsage(input_uncached=1_000_000, input_cached=1_000_000, output_thinking=1_000_000, output_answer=1_000_000)
    result = calculate_cost("gemini-2.5-flash", usage)
    # 0.075 uncached + 0.01875 cached + 0.30 thinking + 0.30 answer
    assert result.priced is True
    assert result.cost_usd == pytest.approx(0.69375)


def test_pro_cost_uses_list_prices_per_million_tokens():
    usage = TokenUsage(input_uncached=2_000_000, input_cached=400_000, output_thinking=100_000, output_answer=300_000)
    result = calculate_cost("gemini-2.5-pro", usage)
    expected = 2 * 1.25 + 0.4 * 0.3125 + 0.4 * 5.00
    assert result.cost_usd == pytest.approx(expected)


def test_small_call_cost_is_exact():
    usage = TokenUsage(input_uncached=12_000, input_cached=8_000, output_thinking=500, output_answer=700)
    expected = (12_000 * 0.075 + 8_000 * 0.01875 + 1_200 * 0.30) / 1_000_000
    assert calculate_cost("gemini-2.5-flash", usage).cost_usd == pytest.approx(expected)


@pytest.mark.parametrize(
    "model, key",
    [
        ("gemini-2.5-flash", "gemini-2.5-flash"),
        ("GEMINI-2.5-PRO", "gemini-2.5-pro"),
        ("gemini-2.5-flash-001", "gemini-2.5-flash"),
        ("publishers/google/models/gemini-2.5-pro", "gemini-2.5-pro"),
        ("models/gemini-2.5-flash", "gemini-2.5-flash"),
    ],
)
def test_model_name_variants_resolve_to_price(model, key):
    assert resolve_price(model)[0] == key


@pytest.mark.parametrize("model", ["gemini-2.5-flash-lite", "gemini-3-flash-preview", "", None])
def test_unknown_models_are_unpriced_not_guessed(model):
    result = calculate_cost(model, TokenUsage(input_uncached=1000, output_answer=1000))
    assert result.priced is False
    assert result.cost_usd == 0.0


def test_zero_tokens_cost_nothing():
    assert calculate_cost("gemini-2.5-pro", TokenUsage()).cost_usd == 0.0


# --------------------------------------------------------------------------- usage parsing


def test_usage_from_genai_splits_cached_and_thinking_tokens():
    usage = usage_from_genai(_genai_response(prompt=1000, cached=400, thoughts=50, answer=200).usage_metadata)
    assert usage == TokenUsage(input_uncached=600, input_cached=400, output_thinking=50, output_answer=200)
    assert usage.total == 1250


def test_usage_from_genai_tolerates_missing_fields():
    meta = SimpleNamespace(prompt_token_count=None, candidates_token_count=10)
    assert usage_from_genai(meta) == TokenUsage(output_answer=10)
    assert usage_from_genai(None) == TokenUsage()


def test_usage_from_langchain_separates_cache_reads_and_reasoning():
    usage = usage_from_langchain(
        {
            "input_tokens": 900,
            "output_tokens": 300,
            "total_tokens": 1200,
            "input_token_details": {"cache_read": 500},
            "output_token_details": {"reasoning": 120},
        }
    )
    assert usage == TokenUsage(input_uncached=400, input_cached=500, output_thinking=120, output_answer=180)


# --------------------------------------------------------------------------- tracker in a graph


class _State(TypedDict, total=False):
    question: str
    intent: str
    sql: str
    sql_error: str | None
    sql_repair_count: int
    rows: list
    answer: str


def _build_graph(*, fail_validation_once: bool = True, explode_in: str | None = None):
    calls = {"validate": 0}

    def classify_intent(state):
        record_llm_response("gemini-2.5-flash", _genai_response(prompt=1000, cached=200, thoughts=0, answer=20))
        return {"intent": "follow_up"}

    def generate_sql(state):
        record_llm_response("gemini-2.5-pro", _genai_response(prompt=5000, cached=4000, thoughts=300, answer=150))
        return {"sql": "SELECT SBU FROM HEXA_DEV.VW_GENAI_REVENUE_SUMMARY_x000D_"}

    def validate_sql(state):
        calls["validate"] += 1
        if fail_validation_once and calls["validate"] == 1:
            return {"sql_error": "column not found"}
        return {"sql_error": None}

    def repair_sql(state):
        record_llm_response("gemini-2.5-flash", _genai_response(prompt=2000, thoughts=0, answer=100))
        return {"sql_repair_count": 1}

    def execute_sql(state):
        if explode_in == "execute_sql":
            raise RuntimeError("warehouse down")
        return {"rows": [{"SBU": "MSG"}]}

    def generate_answer(state):
        # Two LLM calls in one step are summed into that step.
        record_llm_response("gemini-2.5-pro", _genai_response(prompt=3000, thoughts=200, answer=400))
        record_llm_response("gemini-2.5-flash", _genai_response(prompt=100, answer=10))
        return {"answer": "MSG leads"}

    def suggest_followups(state):
        record_llm_response("gemini-2.5-flash", _genai_response(prompt=800, answer=60))
        return {}

    graph = StateGraph(_State)
    nodes = {
        "classify_intent": classify_intent,
        "generate_sql": generate_sql,
        "validate_sql": validate_sql,
        "repair_sql": repair_sql,
        "execute_sql": execute_sql,
        "generate_answer": generate_answer,
        "suggest_followups": suggest_followups,
    }
    for name, fn in nodes.items():
        graph.add_node(name, track_node(name, fn))
    graph.set_entry_point("classify_intent")
    graph.add_edge("classify_intent", "generate_sql")
    graph.add_edge("generate_sql", "validate_sql")
    graph.add_conditional_edges(
        "validate_sql",
        lambda s: "repair_sql" if s.get("sql_error") else "execute_sql",
        {"repair_sql": "repair_sql", "execute_sql": "execute_sql"},
    )
    graph.add_edge("repair_sql", "validate_sql")
    graph.add_edge("execute_sql", "generate_answer")
    graph.add_edge("generate_answer", "suggest_followups")
    graph.add_edge("suggest_followups", END)
    return graph.compile()


def _run(graph, writer, question="revenue by SBU"):
    tracker = TurnTelemetryTracker(question=question, session_id="s1", user_email="a@b.com", writer=writer)
    result = graph.invoke({"question": question}, config={"configurable": {CONFIG_KEY: tracker}})
    tracker.finish(result)
    return tracker, result


def test_tracker_records_each_node_as_an_ordered_step():
    writer = _ListWriter()
    _, result = _run(_build_graph(), writer)

    assert result["answer"] == "MSG leads"
    assert len(writer.records) == 1
    turn, steps = writer.records[0]
    assert [s["step_name"] for s in steps] == [
        "classify_intent",
        "generate_sql",
        "validate_sql",
        "repair_sql",
        "validate_sql",
        "execute_sql",
        "generate_answer",
        "suggest_followups",
    ]
    assert [s["step_order"] for s in steps] == list(range(1, 9))
    assert all(s["turn_id"] == turn["turn_id"] for s in steps)
    assert all(s["latency_seconds"] >= 0 for s in steps)


def test_step_tokens_costs_and_statuses():
    writer = _ListWriter()
    _run(_build_graph(), writer)
    _, steps = writer.records[0]
    by_name = {}
    for step in steps:
        by_name.setdefault(step["step_name"], []).append(step)

    gen_sql = by_name["generate_sql"][0]
    assert gen_sql["model_name"] == "gemini-2.5-pro"
    assert gen_sql["input_tokens"] == 5000
    assert gen_sql["cached_tokens"] == 4000
    assert gen_sql["thinking_tokens"] == 300
    assert gen_sql["output_tokens"] == 150
    assert gen_sql["cost_usd"] == pytest.approx((1000 * 1.25 + 4000 * 0.3125 + 450 * 5.00) / 1e6)

    first_validate, second_validate = by_name["validate_sql"]
    assert first_validate["step_status"] == "failed"
    assert first_validate["error_message"] == "column not found"
    assert second_validate["step_status"] == "success"

    execute = by_name["execute_sql"][0]
    assert execute["cost_usd"] == 0.0
    assert execute["model_name"] is None
    assert execute["input_tokens"] == 0

    answer = by_name["generate_answer"][0]
    assert answer["model_name"] == "gemini-2.5-pro,gemini-2.5-flash"
    detail = json.loads(answer["step_detail_json"])
    assert len(detail["llm_calls"]) == 2
    assert detail["priced"] is True


def test_turn_totals_add_up_from_steps():
    writer = _ListWriter()
    _run(_build_graph(), writer)
    turn, steps = writer.records[0]

    assert turn["input_tokens_uncached"] == 800 + 1000 + 2000 + 3000 + 100 + 800
    assert turn["input_tokens_cached"] == 200 + 4000
    assert turn["output_tokens_thinking"] == 300 + 200
    assert turn["output_tokens_answer"] == 20 + 150 + 100 + 400 + 10 + 60
    assert turn["total_tokens"] == (
        turn["input_tokens_uncached"]
        + turn["input_tokens_cached"]
        + turn["output_tokens_thinking"]
        + turn["output_tokens_answer"]
    )
    assert turn["total_cost_usd"] == pytest.approx(sum(s["cost_usd"] for s in steps))
    assert turn["status"] == "success"
    assert turn["has_sql_repaired"] == 1
    assert turn["is_follow_up"] == 1
    assert turn["subject_area"] == "Revenue"
    assert turn["user_email"] == turn["user_id"] == "a@b.com"
    assert turn["user_rating"] is None
    assert turn["total_latency_seconds"] >= 0


def test_turn_without_repair_or_follow_up():
    writer = _ListWriter()
    _run(_build_graph(fail_validation_once=False), writer)
    turn, steps = writer.records[0]
    assert turn["has_sql_repaired"] == 0
    assert "repair_sql" not in [s["step_name"] for s in steps]


def test_node_exception_propagates_and_is_recorded():
    writer = _ListWriter()
    graph = _build_graph(explode_in="execute_sql")
    tracker = TurnTelemetryTracker(question="q", writer=writer)
    with pytest.raises(RuntimeError, match="warehouse down"):
        graph.invoke({"question": "q"}, config={"configurable": {CONFIG_KEY: tracker}})
    tracker.finish(error=RuntimeError("warehouse down"))

    turn, steps = writer.records[0]
    assert turn["status"] == "failed"
    assert steps[-1]["step_name"] == "execute_sql"
    assert steps[-1]["step_status"] == "error"
    assert "warehouse down" in steps[-1]["error_message"]


def test_graph_runs_unchanged_without_a_tracker():
    result = _build_graph().invoke({"question": "q"})
    assert result["answer"] == "MSG leads"


def test_finish_is_idempotent_and_cancelled_status():
    writer = _ListWriter()
    tracker = TurnTelemetryTracker(question="q", writer=writer)
    tracker.finish(cancelled=True)
    tracker.finish()
    assert len(writer.records) == 1
    assert writer.records[0][0]["status"] == "cancelled"


@pytest.mark.parametrize(
    "state, expected",
    [
        ({"intent": "restricted"}, "restricted"),
        ({"intent": "non_data"}, "non_data"),
        ({"intent": "needs_clarification"}, "clarification"),
        ({"clarification_question": "Which year?"}, "clarification"),
        ({"error": "boom"}, "error"),
        ({"intent": "data_query"}, "success"),
    ],
)
def test_turn_status_from_final_state(state, expected):
    writer = _ListWriter()
    TurnTelemetryTracker(question="q", writer=writer).finish(state)
    assert writer.records[0][0]["status"] == expected


def test_llm_usage_outside_a_step_is_stored_as_unattributed(tmp_path, monkeypatch):
    # No step is active: the calls are not dropped but stored as standalone spend.
    db = str(tmp_path / "history.db")
    ensure_analytics_schema(db)
    monkeypatch.setattr(tracker_mod, "_standalone_db_path", lambda: db)
    record_llm_usage("gemini-2.5-pro", TokenUsage(input_uncached=10))
    record_llm_response("gemini-2.5-pro", _genai_response(prompt=10))
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "SELECT step_name, input_tokens_uncached FROM chatbot_llm_call_analytics WHERE turn_id = 'standalone'"
        ).fetchall()
    assert rows == [("unattributed_call", 10), ("unattributed_call", 10)]


def test_langchain_callback_records_usage_into_current_step():
    writer = _ListWriter()
    tracker = TurnTelemetryTracker(question="q", writer=writer)
    callback = build_usage_callback("gemini-2.5-flash")
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 50,
            "total_tokens": 1050,
            "input_token_details": {"cache_read": 600},
            "output_token_details": {"reasoning": 10},
        },
    )

    def node(state):
        run_id = uuid.uuid4()
        callback.on_chat_model_start({}, [[]], run_id=run_id)
        callback.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)
        return {}

    track_node("classify_intent", node)({}, {"configurable": {CONFIG_KEY: tracker}})
    tracker.finish()
    step = writer.records[0][1][0]
    assert step["input_tokens"] == 1000
    assert step["cached_tokens"] == 600
    assert step["thinking_tokens"] == 10
    assert step["output_tokens"] == 40


# --------------------------------------------------------------------------- never break the turn


def test_pricing_failure_does_not_break_the_node(monkeypatch):
    def broken(*_args, **_kwargs):
        raise ValueError("pricing bug")

    monkeypatch.setattr(pricing, "calculate_cost", broken)
    writer = _ListWriter()
    _, result = _run(_build_graph(), writer)
    assert result["answer"] == "MSG leads"


def test_writer_failure_does_not_break_the_turn():
    class ExplodingWriter:
        def submit(self, *_args):
            raise OSError("disk full")

    _, result = _run(_build_graph(), ExplodingWriter())
    assert result["answer"] == "MSG leads"


def test_tracker_internal_failure_does_not_break_the_turn(monkeypatch):
    writer = _ListWriter()
    tracker = TurnTelemetryTracker(question="q", writer=writer)

    def broken_uuid():
        raise RuntimeError("tracker bug")

    # Every start_step now fails internally; nodes must still run normally.
    monkeypatch.setattr(tracker_mod.uuid, "uuid4", broken_uuid)
    result = _build_graph().invoke({"question": "q"}, config={"configurable": {CONFIG_KEY: tracker}})
    assert result["answer"] == "MSG leads"
    tracker.finish(result)
    turn, steps = writer.records[0]
    assert steps == []
    assert turn["status"] == "success"


def test_analytics_writer_survives_unwritable_database(tmp_path):
    bad_path = str(tmp_path)  # a directory, not a file: every write fails
    writer = AnalyticsWriter(bad_path)
    assert writer.submit({"turn_id": "t1"}, []) is True
    assert writer.flush(timeout=5)


# --------------------------------------------------------------------------- schema + writer


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]


def test_schema_has_spec_columns_wal_and_indexes(db_path):
    ensure_analytics_schema(db_path)
    ensure_analytics_schema(db_path)  # idempotent

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert _columns(conn, "chatbot_turn_analytics") == list(TURN_COLUMNS)
        assert _columns(conn, "chatbot_step_analytics") == list(STEP_COLUMNS)
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {
            "idx_turn_analytics_created",
            "idx_turn_analytics_user",
            "idx_step_analytics_turn",
        } <= indexes
    finally:
        conn.close()


def test_writer_persists_turn_and_steps_to_sqlite(db_path):
    writer = AnalyticsWriter(db_path)
    _run(_build_graph(), writer)
    assert writer.flush(timeout=10)

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        turns = conn.execute("SELECT * FROM chatbot_turn_analytics").fetchall()
        assert len(turns) == 1
        turn = turns[0]
        assert turn["status"] == "success"
        assert turn["question_text"] == "revenue by SBU"
        steps = conn.execute(
            "SELECT step_name, cost_usd FROM chatbot_step_analytics WHERE turn_id=? ORDER BY step_order",
            (turn["turn_id"],),
        ).fetchall()
        assert len(steps) == 8
        assert sum(s["cost_usd"] for s in steps) == pytest.approx(turn["total_cost_usd"])
    finally:
        conn.close()


def test_installed_test_prices_are_used():
    flash = pricing.current_prices()["gemini-2.5-flash"]
    pro = pricing.current_prices()["gemini-2.5-pro"]
    assert (flash.input_uncached, flash.input_cached, flash.output) == (0.075, 0.01875, 0.30)
    assert (pro.input_uncached, pro.input_cached, pro.output) == (1.25, 0.3125, 5.00)
