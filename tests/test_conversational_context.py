"""Deterministic regression tests for the conversational-context helpers in
app/graph.py -- the parts of the follow-up pipeline that do NOT require a
live LLM call. classify_intent()/generate_sql() themselves are closures
inside build_graph() and are exercised only end-to-end (see the live audit
notes); these tests cover the deterministic scaffolding around them:
history serialization and hierarchy-filter merging.
"""

from app.graph import _history_text, _latest_result_text, _merge_hierarchy_filters
from app.history import SQLHistoryStore


def test_history_text_includes_only_the_configured_window():
    store = SQLHistoryStore(max_turns=10, max_rows=20)
    for i in range(8):
        store.append("s1", question=f"q{i}", answer=f"a{i}", sql=f"SELECT {i}")

    # classify_intent calls this with settings.history_max_turns (default 5),
    # independent of how many turns SQLHistoryStore itself retains.
    text = _history_text(store, "s1", max_turns=5)

    assert "q0" not in text and "q1" not in text and "q2" not in text
    assert "q3" in text and "q7" in text


def test_history_text_truncates_long_answers_and_sql():
    store = SQLHistoryStore(max_turns=5, max_rows=20)
    long_answer = "A" * 1000
    long_sql = "SELECT " + "x" * 1000
    store.append("s1", question="q", answer=long_answer, sql=long_sql)

    text = _history_text(store, "s1", max_turns=5)

    # _truncate caps answers at 400 chars and SQL at 200 chars (last 3 chars
    # become "...") before they ever reach the intent-classification prompt:
    # a value the user asked about earlier can be silently cut out of the
    # text the model sees.
    assert len(long_answer) > 400
    assert "A: " + "A" * 397 + "..." in text
    assert "A" * 401 not in text
    assert "SQL: SELECT " + "x" * 190 + "..." in text
    assert "x" * 194 not in text


def test_latest_result_text_only_reflects_the_single_most_recent_turn():
    store = SQLHistoryStore(max_turns=5, max_rows=20)
    store.append(
        "s1",
        question="revenue by region for FY2025",
        answer="South India highest",
        sql="SELECT ...",
        rows_sample=[{"REGION": "SOUTH", "REVENUE": 100}],
        columns=["REGION", "REVENUE"],
    )
    store.append(
        "s1",
        question="what's the weather like",
        answer="I can't help with that.",
        sql=None,
        rows_sample=None,
        columns=None,
    )

    # A pronoun like "its gross margin" resolved two turns after the data
    # turn has nothing to anchor to: _latest_result_text only ever serializes
    # store.latest(), never scans back for the last turn that actually had
    # rows.
    text = _latest_result_text(store, "s1")
    assert text == ""


def test_merge_hierarchy_filters_does_not_pull_forward_previous_turn_filters():
    """hierarchy_filters is rebuilt from scratch every turn.

    _merge_hierarchy_filters only ever sees the LLM's filters for the
    CURRENT turn plus a regex re-extraction of the CURRENT raw question. It
    is never given the previous turn's `state["hierarchy_filters"]` to merge
    into. So a filter established two turns ago (e.g. "for the ESG SBU")
    survives into a plain "only ESG" follow-up only if the intent
    classifier's standalone_question text happens to restate it -- there is
    no structured accumulator carrying it forward independent of that one
    LLM call.
    """
    turn1 = _merge_hierarchy_filters({"sbu": "ESG"}, "gross margin for the ESG SBU for FY2025")
    assert turn1 == {"sbu": "ESG"}

    # Next turn: the user says "only India" and the LLM (correctly, per its
    # own instructions) reports hierarchy_filters for what IT can see in the
    # current turn -- there is no code path that unions this with turn1.
    turn2 = _merge_hierarchy_filters({"country": "India"}, "only India")
    assert turn2 == {"country": "India"}
    assert "sbu" not in turn2
