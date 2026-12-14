"""Deterministic tests for the turn-anchor guardrail added to fix the
"Turn Drift" root cause: classify_intent picks which prior turn a bare
follow-up ("that", "it", "the same thing"...) refers to using a single
temperature=0 LLM sample with no verification. Controlled replay proved
that sample is not reproducible on identical input. These tests cover the
deterministic layer added around it -- detecting a bare referential
follow-up, checking whether a claimed jump to a non-recent turn has any
textual justification, and re-resolving against only the most recent turn
when it doesn't. classify_intent's own decision to invoke this layer lives
in the build_graph() closure and is exercised by the live smoke tests
alongside this file, not here.
"""

from types import SimpleNamespace

from app.graph import (
    _anchor_is_lexically_justified,
    _is_bare_referential_followup,
    _reresolve_against_latest_turn_only,
)


def _turn(question, answer=None, sql=None, summary=None):
    return SimpleNamespace(question=question, answer=answer, sql=sql, summary=summary)


# --- _is_bare_referential_followup -----------------------------------------

def test_bare_referential_phrases_are_detected():
    assert _is_bare_referential_followup("And how does that compare to last financial year?")
    assert _is_bare_referential_followup("Now break that down by country.")
    assert _is_bare_referential_followup("What about just for the UAE?") is False  # names its own subject (UAE), not bare
    assert _is_bare_referential_followup("Can you show that as a chart instead?")
    assert _is_bare_referential_followup("Now show me the same thing just for Kenya.")
    assert _is_bare_referential_followup("Is that good or bad?")


def test_questions_naming_their_own_subject_are_not_bare():
    # These modify or replace something explicitly -- Q1/Q2/Q3 in the audit,
    # all of which passed live testing already. The guardrail must not touch
    # this class of question.
    assert not _is_bare_referential_followup("Remove the South Africa filter.")
    assert not _is_bare_referential_followup("Only ESG.")
    # This is a deliberately approximate, cheap heuristic, not a parser: a
    # few phrasings that DO name their own subject ("Instead show Saudi
    # Arabia", "Make it financial year 2025") still match the referential
    # regex and get flagged "bare." That over-inclusion is harmless -- the
    # guardrail only acts when the model's OWN claimed context_turn is also
    # not the most recent turn AND the rewrite has no lexical justification
    # for that jump, which a plain replace/modify request has no reason to
    # produce. False positives here cost nothing; they just mean the (rare)
    # combined trigger condition gets one more chance to not fire.
    assert _is_bare_referential_followup("Instead show Saudi Arabia.")
    assert _is_bare_referential_followup("Make it financial year 2025.")


def test_long_questions_with_referential_words_are_not_bare():
    long_q = (
        "That said, can you also break down the revenue by region and product "
        "group for the last three financial years including budget variance?"
    )
    assert not _is_bare_referential_followup(long_q)


# --- _anchor_is_lexically_justified -----------------------------------------

def test_unjustified_jump_is_detected():
    # The production-shaped failure family (turns 139-141 in the audit, and
    # independently reproduced live during fix validation): a purely
    # referential raw question carries no content words of its own, so a
    # claimed jump to an older turn is never justified by it -- regardless
    # of what either turn actually contains.
    anchor = _turn(
        question="How does our DIO compare to how much we're owed by customers?",
        answer="DIO was 20.3 days; customer receivables were $921M.",
    )
    latest = _turn(
        question="What's our combined backlog?",
        answer="Combined backlog stands at $4.13 billion (vendor + customer).",
    )
    raw_question = "And how does that compare to last financial year?"
    assert _anchor_is_lexically_justified(raw_question, anchor, latest) is False


def test_checking_the_rewrite_instead_of_the_raw_question_would_be_circular_and_wrong():
    # This is the exact bug this function was rewritten to fix, encoded as a
    # regression test. Live validation of the first version of this
    # guardrail reproduced the real production failure: turn 5 "And how
    # does that compare to last financial year?" claimed context_turn=3 (a
    # "working-capital summary" turn) over the immediately preceding
    # "combined backlog" turn, and classify_intent's own rewrite echoed
    # turn 3's vocabulary right back ("How does the working-capital summary
    # ... compare to the last financial year?") -- because the same LLM
    # call produced the wrong anchor AND the wrong rewrite together, in
    # agreement with each other. Checking the REWRITE against the anchor
    # therefore always finds "justification" for a drifted answer, since a
    # coherent drift is self-consistent by construction. The raw question
    # has no such vocabulary and is correctly unjustified -- that asymmetry
    # is the whole point of using it instead.
    anchor = _turn(
        question="Give me a working-capital summary: inventory, receivables and payables together.",
        answer="Working capital summary: inventory $324M, receivables $853M, payables -$631M.",
    )
    latest = _turn(
        question="What's our combined backlog?",
        answer="Combined backlog stands at $4.13 billion (vendor + customer).",
    )
    raw_question = "And how does that compare to last financial year?"
    drifted_rewrite = "How does the working-capital summary for the current financial year compare to the last financial year?"

    # The raw question is unjustified (correct: no content words of its own).
    assert _anchor_is_lexically_justified(raw_question, anchor, latest) is False
    # The drifted rewrite, if it were checked instead, WOULD look justified
    # -- proving why checking it was the bug.
    assert _anchor_is_lexically_justified(drifted_rewrite, anchor, latest) is True


def test_justified_jump_is_accepted():
    # A jump IS legitimate when the RAW question explicitly names something that
    # only the older turn has -- e.g. reviving a metric from 3 turns back
    # after two intervening unrelated turns, exactly what the prompt's own
    # "resolve against the cumulative context" instruction is meant to allow.
    anchor = _turn(
        question="Gross margin by SBU for FY2025",
        answer="ESG had the highest gross margin at $12M.",
    )
    latest = _turn(
        question="What's our combined backlog?",
        answer="Combined backlog stands at $4.13 billion.",
    )
    raw_question_explicit = "What was gross margin by SBU for FY2024?"
    assert _anchor_is_lexically_justified(raw_question_explicit, anchor, latest) is True


def test_empty_resolved_question_is_never_justified():
    anchor = _turn(question="a", answer="b")
    latest = _turn(question="c", answer="d")
    assert _anchor_is_lexically_justified("   ", anchor, latest) is False


# --- _reresolve_against_latest_turn_only ------------------------------------

class _FakeIntentPrompt:
    """Stand-in for the real ChatPromptTemplate: records the history text it
    was given and returns a message list format_messages() can produce."""

    def __init__(self):
        self.last_history = None

    def format_messages(self, question, history, latest_result):
        self.last_history = history
        return [{"question": question, "history": history, "latest_result": latest_result}]


class _FakeLLM:
    def __init__(self, content):
        self._content = content
        self.invoked_with = None

    def invoke(self, messages):
        self.invoked_with = messages
        return SimpleNamespace(content=self._content)


def test_reresolve_narrows_history_to_a_single_numbered_turn():
    prompt = _FakeIntentPrompt()
    llm = _FakeLLM('{"standalone_question": "What was our combined backlog for last financial year?", "hierarchy_filters": {}}')
    latest = _turn(
        question="What's our combined backlog?",
        answer="Combined backlog stands at $4.13 billion.",
        sql="SELECT ...",
    )

    result = _reresolve_against_latest_turn_only(
        intent_prompt=prompt,
        fast_llm=llm,
        question_text="And how does that compare to last financial year?",
        latest_item=latest,
        latest_result="",
    )

    assert result == {
        "resolved_question": "What was our combined backlog for last financial year?",
        "hierarchy_filters": {},
    }
    # Only one turn is ever shown to the narrowed re-ask -- there is no
    # second candidate turn left for the model to mis-anchor on.
    assert prompt.last_history.count("[Turn") == 1
    assert "[Turn 1] (most recent)" in prompt.last_history
    assert "combined backlog" in prompt.last_history.lower()


def test_reresolve_returns_none_on_malformed_llm_output():
    prompt = _FakeIntentPrompt()
    llm = _FakeLLM("not json at all")
    latest = _turn(question="q", answer="a")

    result = _reresolve_against_latest_turn_only(
        intent_prompt=prompt,
        fast_llm=llm,
        question_text="that",
        latest_item=latest,
        latest_result="",
    )
    assert result is None
