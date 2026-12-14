from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, Optional

from .analytics import user_directory
from .analytics.tracker import CONFIG_KEY, TurnTelemetryTracker
from .config import settings
from .graph import build_graph
from .history import SQLHistoryStore


_history = SQLHistoryStore(
    max_turns=settings.history_max_turns,
    max_rows=settings.history_max_rows,
)
_graph = build_graph(settings, _history)

logger = logging.getLogger(__name__)


def _start_tracker(question: str, session_id: str, user_email: Optional[str]) -> TurnTelemetryTracker | None:
    # Analytics must never block a chat turn, so any failure here just disables it.
    try:
        attrs = user_directory.lookup(user_email)
        return TurnTelemetryTracker(
            question=question,
            session_id=session_id,
            user_email=user_email,
            user_name=attrs.name,
            department=attrs.department,
            work_country=attrs.work_country,
        )
    except Exception:
        logger.warning("Analytics tracker unavailable for this turn", exc_info=True)
        return None


def _graph_config(tracker: TurnTelemetryTracker | None) -> Dict[str, Any] | None:
    if tracker is None:
        return None
    return {"configurable": {CONFIG_KEY: tracker}}


def run_text2sql(
    question: str,
    session_id: str = "default",
    user_email: Optional[str] = None,
    company_name: Optional[str] = None,
) -> Dict:
    state = {
        "question": question,
        "session_id": session_id,
    }
    if user_email:
        state["user_email"] = user_email
    if company_name:
        state["company_name"] = company_name
    tracker = _start_tracker(question, session_id, user_email)
    try:
        result = _graph.invoke(state, config=_graph_config(tracker))
    except BaseException as exc:
        if tracker is not None:
            tracker.finish(error=exc)
        raise
    if tracker is not None:
        tracker.finish(result)
        # Lets the client rate this answer via POST /feedback.
        result = {**result, "turn_id": tracker.turn_id}
    return result


# Human-readable progress labels streamed to the UI as each graph node runs, so the user
# sees "what it is doing now" (a live status) instead of a static spinner. Only nodes that
# represent a meaningful, user-legible phase are listed; unlisted nodes (fast internal steps
# such as SQL validation, result formatting, history storage) emit no status. Keyed by the
# node names registered in app/graph.py.
STATUS_LABELS: Dict[str, str] = {
    "classify_intent": "Understanding your question",
    "resolve_hierarchy_filters": "Resolving filters",
    "retrieve_context": "Reviewing the data model",
    "generate_sql": "Generating the query",
    "repair_sql": "Fixing the query",
    "execute_sql": "Fetching the data",
    "generate_answer": "Analyzing the results",
    "forecast": "Running the forecast",
    "generate_forecast_answer": "Interpreting the forecast",
    "suggest_followups": "Preparing follow-up questions",
    "chart": "Building the chart",
    "follow_up_answer": "Answering your follow-up",
    "clarify": "Preparing a clarification",
    "refine": "Refining the request",
}


def run_text2sql_stream(
    question: str,
    session_id: str = "default",
    user_email: Optional[str] = None,
    company_name: Optional[str] = None,
) -> Iterator[Dict[str, Any]]:
    tracker = _start_tracker(question, session_id, user_email)
    completed = False
    error: BaseException | None = None
    try:
        for event in _stream_events(question, session_id, user_email, company_name, _graph_config(tracker)):
            if event.get("stage") == "done":
                completed = True
                if tracker is not None:
                    # Lets the client rate this answer via POST /feedback.
                    event = {**event, "turn_id": tracker.turn_id}
            yield event
    except GeneratorExit:
        raise
    except BaseException as exc:
        error = exc
        raise
    finally:
        # A consumer that stops early (client disconnect) closes the generator;
        # that turn is recorded as cancelled.
        if tracker is not None:
            tracker.finish(error=error, cancelled=not completed and error is None)


def _stream_events(
    question: str,
    session_id: str,
    user_email: Optional[str],
    company_name: Optional[str],
    config: Dict[str, Any] | None,
) -> Iterator[Dict[str, Any]]:
    state: Dict[str, Any] = {
        "question": question,
        "session_id": session_id,
    }
    if user_email:
        state["user_email"] = user_email
    if company_name:
        state["company_name"] = company_name

    last_sql: str | None = None
    pending_sql: str | None = None
    last_answer: str | None = None
    sent_rows = False
    sent_followups = False
    sent_chart = False
    sent_forecast = False
    chart_seen = False
    pending_followups: list[str] | None = None
    from_history = False

    for mode, chunk in _graph.stream(state, config=config, stream_mode=["updates", "debug"]):
        # "debug" fires a task event as each node is ABOUT to run - that is what we turn into
        # a live "doing X now" status, so the label leads the work instead of trailing it by
        # one node (which is all "updates", emitted only after a node finishes, could give).
        if mode == "debug":
            if isinstance(chunk, dict) and chunk.get("type") == "task":
                node_name = (chunk.get("payload") or {}).get("name")
                label = STATUS_LABELS.get(node_name)
                if label:
                    yield {"stage": "status", "step": node_name, "label": label}
            continue

        update = chunk
        if not isinstance(update, dict):
            continue
        for node_name, payload in update.items():
            if not isinstance(payload, dict):
                continue
            if payload.get("from_history"):
                from_history = True

            sql = payload.get("sql")
            if sql and sql != last_sql:
                last_sql = sql
                if from_history:
                    pending_sql = None
                else:
                    pending_sql = sql

            if "rows" in payload and not sent_rows and not from_history:
                rows = payload.get("rows")
                if rows is not None:
                    if pending_sql is not None:
                        yield {"stage": "sql", "sql": pending_sql}
                        pending_sql = None
                    sent_rows = True
                    yield {
                        "stage": "table",
                        "rows": rows,
                        "columns": payload.get("columns"),
                    }

            if "forecast_result" in payload and not sent_forecast and not from_history:
                forecast = payload.get("forecast_result")
                if isinstance(forecast, dict) and forecast:
                    if pending_sql is not None:
                        yield {"stage": "sql", "sql": pending_sql}
                        pending_sql = None
                    sent_forecast = True
                    yield {
                        "stage": "forecast",
                        "forecast": forecast,
                        "training_end_fy": forecast.get("training_end_fy"),
                        "forecast_fys": forecast.get("forecast_fys") or [],
                    }

            answer = payload.get("answer")
            if answer and answer != last_answer:
                last_answer = answer
                if pending_sql is not None and not from_history:
                    yield {"stage": "sql", "sql": pending_sql}
                    pending_sql = None
                yield {"stage": "answer", "answer": answer, "from_history": from_history}

            if "chart_options" in payload and not from_history:
                chart_seen = True
                chart_options = payload.get("chart_options")
                has_chart = (
                    isinstance(chart_options, dict)
                    and chart_options.get("shape") not in (None, "none")
                    and chart_options.get("options")
                )
                if has_chart and not sent_chart:
                    sent_chart = True
                    yield {"stage": "chart", "chart_options": chart_options}
                if pending_followups is not None and not sent_followups:
                    sent_followups = True
                    yield {
                        "stage": "followups",
                        "followup_questions": pending_followups,
                        "from_history": from_history,
                    }

            if "followup_questions" in payload:
                followups = payload.get("followup_questions") or []
                if chart_seen:
                    if not sent_followups:
                        sent_followups = True
                        yield {
                            "stage": "followups",
                            "followup_questions": followups,
                            "from_history": from_history,
                        }
                else:
                    pending_followups = followups

            error = payload.get("error")
            if error:
                yield {"stage": "error", "error": error}

    if pending_followups is not None and not sent_followups:
        yield {
            "stage": "followups",
            "followup_questions": pending_followups,
            "from_history": from_history,
        }

    if pending_sql is not None and not from_history:
        yield {"stage": "sql", "sql": pending_sql}

    yield {"stage": "done"}
