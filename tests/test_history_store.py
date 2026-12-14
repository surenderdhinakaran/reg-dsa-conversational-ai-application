"""Conversational-context regression tests for the in-memory turn store.

These pin down the sliding-window and "skip empty SQL" behaviours that
app/graph.py relies on when resolving follow-up questions. They exist
because a live audit found real production conversations where a
follow-up silently resolved against a turn several steps older than the
immediately preceding one -- this file documents, deterministically, the
exact truncation/eviction/skip rules that make that possible.
"""

from app.history import SQLHistoryStore


def test_history_window_evicts_oldest_turn_beyond_max_turns():
    store = SQLHistoryStore(max_turns=5, max_rows=20)
    for i in range(7):
        store.append("s1", question=f"q{i}", answer=f"a{i}", sql=f"SELECT {i}")

    kept = [item.question for item in store.history("s1")]

    # Only the most recent 5 of 7 turns survive; turns q0 and q1 are gone
    # entirely -- a follow-up referring back to them has no history text to
    # resolve against, and the LLM will not even be told they existed.
    assert kept == ["q2", "q3", "q4", "q5", "q6"]


def test_latest_sql_skips_turns_with_no_sql_and_returns_an_older_turn():
    """A clarification-only turn (no SQL run) is invisible to latest_sql().

    This is the deterministic half of a real failure seen in production:
    Turn A ran SQL X. Turn B ("which end customer buys the most of this
    brand?") needed clarification and ran no SQL. Turn C ("what about last
    year, same period?") asked generate_sql for "Previous SQL" context and
    got turn A's SQL back -- three turns removed from B, which is what the
    user had just asked. The follow-up then silently continued turn A's
    topic instead of turn B's, or asking the user to first answer B's
    clarification.
    """
    store = SQLHistoryStore(max_turns=5, max_rows=20)
    store.append("s1", question="industry breakdown", answer="ok", sql="SELECT INDUSTRY ...")
    store.append("s1", question="which end customer buys the most of this brand?", answer="Which brand?", sql=None)

    # latest_sql() reaches straight past the unresolved clarification turn.
    assert store.latest_sql("s1") == "SELECT INDUSTRY ..."


def test_latest_returns_the_most_recent_turn_even_when_it_has_no_sql():
    store = SQLHistoryStore(max_turns=5, max_rows=20)
    store.append("s1", question="industry breakdown", answer="ok", sql="SELECT INDUSTRY ...")
    store.append("s1", question="which end customer buys the most of this brand?", answer="Which brand?", sql=None)

    latest = store.latest("s1")
    assert latest.question == "which end customer buys the most of this brand?"
    assert latest.sql is None


def test_rows_sample_is_capped_at_max_rows_independent_of_history_max_rows_setting():
    store = SQLHistoryStore(max_turns=5, max_rows=3)
    rows = [{"i": i} for i in range(10)]
    store.append("s1", question="q", answer="a", sql="SELECT 1", rows_sample=rows)

    stored = store.latest("s1").rows_sample
    assert len(stored) == 3


def test_sessions_are_isolated_from_each_other():
    store = SQLHistoryStore(max_turns=5, max_rows=20)
    store.append("session-a", question="revenue for FY2026", answer="4.2B", sql="SELECT ...")

    # A brand-new session_id (e.g. a fresh browser tab, or an id collision
    # from `web-${Date.now()}` firing twice in the same millisecond) starts
    # with a genuinely empty history -- no cross-session leakage here.
    assert store.history("session-b") == []
    assert store.latest("session-b") is None
    assert store.latest_sql("session-b") is None
