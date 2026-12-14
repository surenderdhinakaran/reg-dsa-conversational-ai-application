"""Per-turn telemetry for the text2sql LangGraph pipeline.

How it fits together:
- pipeline.py creates one TurnTelemetryTracker per chat turn and passes it to the
  graph through ``config["configurable"]["analytics_tracker"]``.
- graph.py wraps every node with ``track_node``. The wrapper times the node and
  marks it as the "current step" (a context variable) while it runs.
- llm.py calls ``record_llm_response`` after each Gemini call; the usage is
  attributed to whichever step is current. Calls made outside a tracked step
  (or on a thread that did not inherit the context) are ignored.
- ``finish`` builds the turn and step rows and queues them on the background
  writer.

Every public entry point swallows its own errors: telemetry must never fail or
slow down a chat turn.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .pricing import TokenUsage, calculate_cost

logger = logging.getLogger(__name__)

CONFIG_KEY = "analytics_tracker"

_ERROR_MESSAGE_LIMIT = 2000
_SUBJECT_RE = re.compile(r"\bVW_GENAI_([A-Z0-9_]+)", re.IGNORECASE)
_SUBJECT_NOISE_RE = re.compile(r"(_X000D_|_SUMMARY)+$", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _truncate(text: str | None, limit: int = _ERROR_MESSAGE_LIMIT) -> str | None:
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------------------------------------------------- usage


def usage_from_genai(usage_metadata: Any) -> TokenUsage:
    """Read google-genai ``response.usage_metadata``.

    ``prompt_token_count`` includes cached tokens; ``candidates_token_count``
    excludes thinking tokens, which come separately as ``thoughts_token_count``.
    """
    if usage_metadata is None:
        return TokenUsage()
    prompt = _as_int(getattr(usage_metadata, "prompt_token_count", 0))
    cached = min(prompt, _as_int(getattr(usage_metadata, "cached_content_token_count", 0)))
    return TokenUsage(
        input_uncached=prompt - cached,
        input_cached=cached,
        output_thinking=_as_int(getattr(usage_metadata, "thoughts_token_count", 0)),
        output_answer=_as_int(getattr(usage_metadata, "candidates_token_count", 0)),
    )


def usage_from_langchain(usage_metadata: Mapping[str, Any] | None) -> TokenUsage:
    """Read LangChain ``AIMessage.usage_metadata``.

    ``input_tokens`` includes cache reads; ``output_tokens`` includes reasoning.
    """
    if not usage_metadata:
        return TokenUsage()
    input_total = _as_int(usage_metadata.get("input_tokens"))
    output_total = _as_int(usage_metadata.get("output_tokens"))
    in_details = usage_metadata.get("input_token_details") or {}
    out_details = usage_metadata.get("output_token_details") or {}
    cached = min(input_total, _as_int(in_details.get("cache_read")))
    thinking = min(output_total, _as_int(out_details.get("reasoning")))
    return TokenUsage(
        input_uncached=input_total - cached,
        input_cached=cached,
        output_thinking=thinking,
        output_answer=output_total - thinking,
    )


def usage_from_response(response: Any) -> TokenUsage:
    """Token usage from either a google-genai response or a LangChain message."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return TokenUsage()
    if isinstance(meta, Mapping):
        return usage_from_langchain(meta)
    return usage_from_genai(meta)


# --------------------------------------------------------------------------- steps


@dataclass
class LLMCall:
    model: str
    usage: TokenUsage
    cost_usd: float
    priced: bool
    latency_seconds: float | None = None
    status: str = "success"
    error: str | None = None


@dataclass
class StepRecord:
    step_id: str
    step_order: int
    step_name: str
    created_at: str
    started: float
    latency_seconds: float = 0.0
    status: str = "running"
    error_message: str | None = None
    llm_calls: list[LLMCall] = field(default_factory=list)
    detail: dict[str, Any] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_call(self, call: LLMCall) -> None:
        with self.lock:
            self.llm_calls.append(call)

    def totals(self) -> TokenUsage:
        with self.lock:
            calls = list(self.llm_calls)
        return TokenUsage(
            input_uncached=sum(c.usage.input_uncached for c in calls),
            input_cached=sum(c.usage.input_cached for c in calls),
            output_thinking=sum(c.usage.output_thinking for c in calls),
            output_answer=sum(c.usage.output_answer for c in calls),
        )

    def cost(self) -> float:
        with self.lock:
            return sum(c.cost_usd for c in self.llm_calls)

    def model_name(self) -> str | None:
        with self.lock:
            models = list(dict.fromkeys(c.model for c in self.llm_calls if c.model))
        return ",".join(models) or None

    def to_row(self, turn_id: str) -> dict[str, Any]:
        usage = self.totals()
        with self.lock:
            calls = list(self.llm_calls)
        detail = dict(self.detail)
        if calls:
            detail["llm_calls"] = [
                {
                    "model": c.model,
                    "input_tokens_uncached": c.usage.input_uncached,
                    "input_tokens_cached": c.usage.input_cached,
                    "output_tokens_thinking": c.usage.output_thinking,
                    "output_tokens_answer": c.usage.output_answer,
                    "cost_usd": c.cost_usd,
                    "priced": c.priced,
                    "latency_seconds": None if c.latency_seconds is None else round(c.latency_seconds, 4),
                    "status": c.status,
                    **({"error": _truncate(c.error, 500)} if c.error else {}),
                }
                for c in calls
            ]
            detail["priced"] = all(c.priced for c in calls)
        return {
            "step_id": self.step_id,
            "turn_id": turn_id,
            "step_order": self.step_order,
            "step_name": self.step_name,
            "model_name": self.model_name(),
            "latency_seconds": round(self.latency_seconds, 4),
            "input_tokens": usage.input_total,
            "output_tokens": usage.output_answer,
            "cached_tokens": usage.input_cached,
            "thinking_tokens": usage.output_thinking,
            "cost_usd": self.cost(),
            "priced": int(all(c.priced for c in calls)) if calls else 1,
            "step_status": self.status,
            "error_message": _truncate(self.error_message),
            "step_detail_json": json.dumps(detail, ensure_ascii=True, default=str) if detail else None,
            "created_at": self.created_at,
        }


_current_step: ContextVar[StepRecord | None] = ContextVar("analytics_current_step", default=None)


def record_llm_usage(model: str | None, usage: TokenUsage, latency_seconds: float | None = None) -> None:
    """Attribute one LLM call to the step currently running. No-op outside a step."""
    try:
        step = _current_step.get()
        if step is None:
            return
        cost = calculate_cost(model, usage)
        step.add_call(
            LLMCall(
                model=model or "",
                usage=usage,
                cost_usd=cost.cost_usd,
                priced=cost.priced,
                latency_seconds=latency_seconds,
            )
        )
    except Exception:
        logger.debug("Analytics: record_llm_usage failed", exc_info=True)


def record_llm_failure(model: str | None, error: BaseException | str, latency_seconds: float | None = None) -> None:
    """Record an LLM call that raised. It has no tokens and no cost."""
    try:
        step = _current_step.get()
        if step is None:
            return
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        step.add_call(
            LLMCall(
                model=model or "",
                usage=TokenUsage(),
                cost_usd=0.0,
                priced=True,
                latency_seconds=latency_seconds,
                status="error",
                error=message,
            )
        )
    except Exception:
        logger.debug("Analytics: record_llm_failure failed", exc_info=True)


def record_llm_response(model: str | None, response: Any, latency_seconds: float | None = None) -> None:
    """Record usage from a Gemini/LangChain response object. Never raises."""
    try:
        if _current_step.get() is None:
            return
        record_llm_usage(model, usage_from_response(response), latency_seconds)
    except Exception:
        logger.debug("Analytics: record_llm_response failed", exc_info=True)


def build_usage_callback(model: str) -> Any:
    """LangChain callback that records usage for ChatGoogleGenerativeAI calls."""
    from langchain_core.callbacks import BaseCallbackHandler

    class _UsageCallback(BaseCallbackHandler):
        raise_error = False

        def __init__(self) -> None:
            self._started: dict[Any, float] = {}

        def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: Any, **kwargs: Any) -> None:
            self._started[run_id] = time.perf_counter()

        def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
            try:
                started = self._started.pop(run_id, None)
                latency = None if started is None else time.perf_counter() - started
                for generations in getattr(response, "generations", None) or []:
                    for generation in generations:
                        message = getattr(generation, "message", None)
                        if message is not None:
                            record_llm_response(model, message, latency)
            except Exception:
                logger.debug("Analytics: usage callback failed", exc_info=True)

        def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
            started = self._started.pop(run_id, None)
            record_llm_failure(model, error, None if started is None else time.perf_counter() - started)

    return _UsageCallback()


# --------------------------------------------------------------------------- turn


# State keys worth copying into a step's detail JSON when a node returns them.
_DETAIL_KEYS = ("intent", "followup_action", "row_count", "sql_repair_count", "sql_valid", "from_history")
# State keys the turn summary needs.
_STATE_KEYS = (
    "intent",
    "sql",
    "error",
    "sql_repair_count",
    "sql_repair_attempted",
    "clarification_question",
    "no_data_reason",
    "is_forecast",
    "from_history",
    "answer",
)


class TurnTelemetryTracker:
    """Collects timing, tokens and cost for one chat turn."""

    def __init__(
        self,
        *,
        question: str,
        session_id: str | None = None,
        user_email: str | None = None,
        user_id: str | None = None,
        user_name: str | None = None,
        department: str | None = None,
        work_country: str | None = None,
        writer: Any = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.turn_id = uuid.uuid4().hex
        self.created_at = _now_iso()
        self.question = question
        self.session_id = session_id
        self.user_email = user_email
        self.user_id = user_id or user_email
        self.user_name = user_name
        self.department = department
        self.work_country = work_country
        self._writer = writer
        self._clock = clock
        self._started = clock()
        self._steps: list[StepRecord] = []
        self._state: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._finished = False
        writer_obj = self._get_writer()
        if writer_obj is not None and hasattr(writer_obj, "begin_turn"):
            try:
                writer_obj.begin_turn(self.turn_id)
            except Exception:
                logger.debug("Analytics: begin_turn failed", exc_info=True)

    def _get_writer(self) -> Any:
        if self._writer is None:
            from .store import get_default_writer

            self._writer = get_default_writer()
        return self._writer

    def _turn_meta(self) -> dict[str, Any]:
        """Turn fields known before the turn ends, journaled with each step for crash recovery."""
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "user_name": self.user_name,
            "user_email": self.user_email,
            "department": self.department,
            "work_country": self.work_country,
            "question_text": self.question,
            "created_at": self.created_at,
        }

    def _journal_step(self, step: StepRecord) -> None:
        try:
            writer_obj = self._get_writer()
            if writer_obj is not None and hasattr(writer_obj, "journal_step"):
                writer_obj.journal_step(self._turn_meta(), step.to_row(self.turn_id))
        except Exception:
            logger.debug("Analytics: journal_step failed", exc_info=True)

    # -- steps -------------------------------------------------------------

    def start_step(self, name: str) -> StepRecord | None:
        try:
            with self._lock:
                step = StepRecord(
                    step_id=uuid.uuid4().hex,
                    step_order=len(self._steps) + 1,
                    step_name=name,
                    created_at=_now_iso(),
                    started=self._clock(),
                )
                self._steps.append(step)
            return step
        except Exception:
            logger.debug("Analytics: start_step failed", exc_info=True)
            return None

    def end_step(
        self,
        step: StepRecord | None,
        *,
        result: Any = None,
        error: BaseException | None = None,
    ) -> None:
        if step is None:
            return
        try:
            self._end_step(step, result=result, error=error)
        finally:
            self._journal_step(step)

    def _end_step(self, step: StepRecord, *, result: Any, error: BaseException | None) -> None:
        try:
            step.latency_seconds = max(0.0, self._clock() - step.started)
            if error is not None:
                step.status = "error"
                step.error_message = f"{type(error).__name__}: {error}"
                return
            step.status = "success"
            if isinstance(result, Mapping):
                self.observe_state(result)
                for key in _DETAIL_KEYS:
                    if key in result and result[key] is not None:
                        step.detail[key] = result[key]
                failure = result.get("sql_error") or result.get("error")
                if failure:
                    step.status = "failed"
                    step.error_message = str(failure)
        except Exception:
            logger.debug("Analytics: end_step failed", exc_info=True)

    def observe_state(self, update: Mapping[str, Any]) -> None:
        try:
            with self._lock:
                for key in _STATE_KEYS:
                    if key in update:
                        self._state[key] = update[key]
        except Exception:
            logger.debug("Analytics: observe_state failed", exc_info=True)

    @property
    def steps(self) -> list[StepRecord]:
        with self._lock:
            return list(self._steps)

    # -- summary -----------------------------------------------------------

    def _status(self, error: BaseException | None, cancelled: bool) -> str:
        state = self._state
        if error is not None:
            return "failed"
        if cancelled:
            return "cancelled"
        if state.get("error"):
            return "error"
        intent = state.get("intent")
        if intent == "restricted":
            return "restricted"
        if intent == "non_data":
            return "non_data"
        if intent == "needs_clarification" or state.get("clarification_question") or state.get("no_data_reason"):
            return "clarification"
        return "success"

    def _subject_area(self) -> str | None:
        if self._state.get("is_forecast") or self._state.get("intent") == "forecast":
            return "Forecast"
        match = _SUBJECT_RE.search(self._state.get("sql") or "")
        if not match:
            return None
        name = _SUBJECT_NOISE_RE.sub("", match.group(1).upper()).strip("_")
        return name.replace("_", " ").title() or None

    def build_records(
        self,
        error: BaseException | None = None,
        cancelled: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        steps = self.steps
        step_rows = [step.to_row(self.turn_id) for step in steps]
        totals = [step.totals() for step in steps]
        uncached = sum(t.input_uncached for t in totals)
        cached = sum(t.input_cached for t in totals)
        thinking = sum(t.output_thinking for t in totals)
        answer = sum(t.output_answer for t in totals)
        repaired = any(s.step_name == "repair_sql" for s in steps) or _as_int(self._state.get("sql_repair_count")) > 0
        turn = {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "user_name": self.user_name,
            "user_email": self.user_email,
            "department": self.department,
            "work_country": self.work_country,
            "question_text": self.question,
            "subject_area": self._subject_area(),
            "status": self._status(error, cancelled),
            "has_sql_repaired": int(bool(repaired)),
            "is_follow_up": int(self._state.get("intent") == "follow_up"),
            "total_latency_seconds": round(max(0.0, self._clock() - self._started), 4),
            "total_tokens": uncached + cached + thinking + answer,
            "input_tokens_uncached": uncached,
            "input_tokens_cached": cached,
            "output_tokens_thinking": thinking,
            "output_tokens_answer": answer,
            "total_cost_usd": sum(row["cost_usd"] for row in step_rows),
            "user_rating": None,
            "created_at": self.created_at,
            "generated_sql": self._state.get("sql") or None,
            "answer_text": self._state.get("answer") or None,
        }
        return turn, step_rows

    def finish(
        self,
        final_state: Mapping[str, Any] | None = None,
        *,
        error: BaseException | None = None,
        cancelled: bool = False,
    ) -> dict[str, Any] | None:
        """Close the turn and queue it for writing. Safe to call more than once."""
        try:
            with self._lock:
                if self._finished:
                    return None
                self._finished = True
            if final_state:
                self.observe_state(final_state)
            turn, steps = self.build_records(error=error, cancelled=cancelled)
            writer = self._get_writer()
            if writer is not None:
                writer.submit(turn, steps)
            return turn
        except Exception:
            logger.warning("Analytics: failed to finish turn %s", self.turn_id, exc_info=True)
            return None


# --------------------------------------------------------------------------- graph hook


def tracker_from_config(config: Any) -> TurnTelemetryTracker | None:
    try:
        configurable = (config or {}).get("configurable") or {}
        tracker = configurable.get(CONFIG_KEY)
        return tracker if isinstance(tracker, TurnTelemetryTracker) else None
    except (AttributeError, TypeError):  # config is not a mapping
        return None


def track_node(name: str, fn: Callable[[Any], Any]) -> Callable[..., Any]:
    """Wrap a LangGraph node so each run becomes one analytics step.

    The node's own behaviour is unchanged: its result is returned as-is and its
    exceptions propagate. Without a tracker in the config it is a plain call.
    """
    from langchain_core.runnables import RunnableConfig

    def node(state: Any, config: RunnableConfig) -> Any:
        tracker = tracker_from_config(config)
        if tracker is None:
            return fn(state)
        step = tracker.start_step(name)
        token = _current_step.set(step)
        try:
            result = fn(state)
        except BaseException as exc:
            tracker.end_step(step, error=exc)
            raise
        finally:
            _current_step.reset(token)
        tracker.end_step(step, result=result)
        return result

    node.__name__ = getattr(fn, "__name__", name)
    node.__doc__ = getattr(fn, "__doc__", None)
    return node
