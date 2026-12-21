"""Per-turn telemetry for the text2sql LangGraph pipeline.

How it fits together:
- pipeline.py creates one TurnTelemetryTracker per chat turn and passes it to the
  graph through ``config["configurable"]["analytics_tracker"]``.
- graph.py wraps every node with ``track_node``. The wrapper times the node and
  marks it as the "current step" (a context variable) while it runs.
- llm.py calls ``record_llm_response`` after each LLM call (any provider); the
  usage, the requested model and the model that actually answered are
  attributed to whichever step is current. Cost follows the answering model. Calls made outside a tracked step
  (or on a thread that did not inherit the context) are ignored.
- ``finish`` builds the turn and step rows and queues them on the background
  writer.
- Work a step hands to a background thread (the user-profile refresh) is
  wrapped with ``bind_to_current_step``: its calls still belong to that step.
  A call that lands after the turn finished re-submits the whole turn (writes
  are idempotent upserts), so late costs still reach the question's total.
- Besides chat calls, a step can record embeddings (``record_embedding``,
  billed per character) and context-cache creation and storage
  (``record_cache_create`` / ``record_cache_storage``). Each is one row in the
  call table with its ``call_kind``.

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
from typing import Any

from .db import non_negative_int, utc_now_iso
from .pricing.book import (
    KIND_CACHE_CREATE,
    KIND_CACHE_STORAGE,
    KIND_EMBEDDING,
    KIND_LLM,
    NON_STANDARD_TIERS,
    CostResult,
    TokenUsage,
    cost_for_call,
    model_name_candidates,
)
from .providers import UNKNOWN, infer_provider, read_response
from .writer import get_default_writer

logger = logging.getLogger(__name__)

CONFIG_KEY = "analytics_tracker"

_ERROR_MESSAGE_LIMIT = 2000
_SUBJECT_RE = re.compile(r"\bVW_GENAI_([A-Z0-9_]+)", re.IGNORECASE)
_SUBJECT_NOISE_RE = re.compile(r"(_X000D_|_SUMMARY)+$", re.IGNORECASE)


def _truncate(text: str | None, limit: int = _ERROR_MESSAGE_LIMIT) -> str | None:
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def model_was_rerouted(requested: str | None, served: str | None) -> bool:
    """True when the provider answered with a different model than requested.

    Dated builds of the same model ('gpt-4o' -> 'gpt-4o-2024-08-06',
    'gemini-2.5-flash' -> 'gemini-2.5-flash-001') are not a reroute.
    """
    if not requested or not served:
        return False
    return model_name_candidates(requested)[-1] != model_name_candidates(served)[-1]


# --------------------------------------------------------------------------- steps


@dataclass
class LLMCall:
    """One LLM request. Cost follows ``billed_model``: the model that answered."""

    requested_model: str
    usage: TokenUsage
    cost: CostResult
    response_model: str | None = None
    provider: str | None = None
    service_tier: str | None = None
    latency_seconds: float | None = None
    status: str = "success"
    error: str | None = None
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=utc_now_iso)
    kind: str = KIND_LLM
    billed_units: float = 0.0  # characters (embedding) or token-hours (cache storage)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def billed_model(self) -> str:
        return self.response_model or self.requested_model

    @property
    def cost_usd(self) -> float:
        return self.cost.cost_usd

    @property
    def priced(self) -> bool:
        return self.cost.priced

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "model": self.billed_model,
            "requested_model": self.requested_model or None,
            "response_model": self.response_model,
            "provider": self.provider,
            "rerouted": model_was_rerouted(self.requested_model, self.response_model),
            "service_tier": self.service_tier,
            "input_tokens_uncached": self.usage.input_uncached,
            "input_tokens_cached": self.usage.input_cached,
            "input_tokens_cache_write": self.usage.input_cache_write,
            "output_tokens_thinking": self.usage.output_thinking,
            "output_tokens_answer": self.usage.output_answer,
            "cost_usd": self.cost.cost_usd,
            "input_cost_usd": self.cost.input_cost_usd,
            "cached_input_cost_usd": self.cost.cached_input_cost_usd,
            "cache_write_cost_usd": self.cost.cache_write_cost_usd,
            "output_cost_usd": self.cost.output_cost_usd,
            "priced": self.cost.priced,
            "price": self.cost.price_snapshot(),
            "latency_seconds": None if self.latency_seconds is None else round(self.latency_seconds, 4),
            "status": self.status,
            "created_at": self.created_at,
            "kind": self.kind,
            **({"billed_units": self.billed_units} if self.billed_units else {}),
            **self.extra,
            **({"error": _truncate(self.error, 500)} if self.error else {}),
        }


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
    owner: TurnTelemetryTracker | None = field(default=None, repr=False, compare=False)

    def add_call(self, call: LLMCall) -> None:
        with self.lock:
            self.llm_calls.append(call)
        if self.owner is not None:
            self.owner.call_added()

    def totals(self) -> TokenUsage:
        with self.lock:
            calls = list(self.llm_calls)
        return TokenUsage(
            input_uncached=sum(c.usage.input_uncached for c in calls),
            input_cached=sum(c.usage.input_cached for c in calls),
            input_cache_write=sum(c.usage.input_cache_write for c in calls),
            output_thinking=sum(c.usage.output_thinking for c in calls),
            output_answer=sum(c.usage.output_answer for c in calls),
        )

    def cost(self) -> float:
        with self.lock:
            return sum(c.cost_usd for c in self.llm_calls)

    def model_name(self) -> str | None:
        with self.lock:
            models = list(dict.fromkeys(c.billed_model for c in self.llm_calls if c.billed_model))
        return ",".join(models) or None

    def to_row(self, turn_id: str) -> dict[str, Any]:
        usage = self.totals()
        with self.lock:
            calls = list(self.llm_calls)
        detail = dict(self.detail)
        if calls:
            detail["llm_calls"] = [c.to_dict() for c in calls]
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
# Kind given to chat calls recorded in this context (e.g. "profile_refresh").
_call_kind: ContextVar[str | None] = ContextVar("analytics_call_kind", default=None)
_warned_tiers: set[str] = set()


def current_step() -> StepRecord | None:
    """The step calls are attributed to right now, if any."""
    return _current_step.get()


def current_tracker() -> TurnTelemetryTracker | None:
    step = _current_step.get()
    return step.owner if step is not None else None


def bind_to_current_step(fn: Callable[..., Any], *, kind: str | None = None) -> Callable[..., Any]:
    """Wrap ``fn`` so calls it makes on another thread count on the current step.

    Capture happens now (on the node's thread); the wrapper may run later on a
    thread pool. Its calls are recorded with ``kind`` (e.g. ``profile_refresh``)
    and, if the turn already finished, re-submit it with the new cost.
    """
    step = _current_step.get()

    def bound(*args: Any, **kwargs: Any) -> Any:
        step_token = _current_step.set(step)
        kind_token = _call_kind.set(kind)
        try:
            return fn(*args, **kwargs)
        finally:
            _call_kind.reset(kind_token)
            _current_step.reset(step_token)

    bound.__name__ = getattr(fn, "__name__", "bound")
    return bound


def _note_tier(service_tier: str | None) -> None:
    if service_tier in NON_STANDARD_TIERS and service_tier not in _warned_tiers:
        _warned_tiers.add(service_tier)
        logger.warning(
            "Analytics: calls are served on the %s tier but priced at standard list rates; "
            "see non_standard_tier_calls on /pricing/status",
            service_tier,
        )


def _resolve_provider(provider: str | None, requested: str | None, served: str | None) -> str:
    if provider:
        return provider.strip().lower()
    for name in (served, requested):
        guess = infer_provider(name)
        if guess != UNKNOWN:
            return guess
    return UNKNOWN


def record_llm_usage(
    model: str | None,
    usage: TokenUsage,
    latency_seconds: float | None = None,
    *,
    response_model: str | None = None,
    provider: str | None = None,
    service_tier: str | None = None,
    kind: str | None = None,
) -> None:
    """Attribute one LLM call to the step currently running.

    ``model`` is the model requested; ``response_model`` the one the provider
    says answered. Cost is computed on the answering model. Outside a step the
    call is still stored, as unattributed spend (see ``_unattributed``).
    """
    try:
        step = _current_step.get()
        if step is None:
            _unattributed(
                record_llm_usage,
                model,
                usage,
                latency_seconds,
                response_model=response_model,
                provider=provider,
                service_tier=service_tier,
                kind=kind,
            )
            return
        served = (response_model or "").strip() or None
        billed = served or model
        call = LLMCall(
            requested_model=model or "",
            response_model=served,
            provider=_resolve_provider(provider, model, served),
            service_tier=service_tier,
            usage=usage,
            cost=CostResult(cost_usd=0.0, priced=False, price_key=None),
            latency_seconds=latency_seconds,
            kind=kind or _call_kind.get() or KIND_LLM,
        )
        call.cost = cost_for_call(billed, usage, call.created_at, call.provider, service_tier)
        if served and model_was_rerouted(model, served):
            logger.info("Analytics: model %s was served by %s; cost follows %s", model, served, served)
        _note_tier(service_tier)
        step.add_call(call)
    except Exception:
        logger.debug("Analytics: record_llm_usage failed", exc_info=True)


# Rough tokens per character for Gemini text, used only when Google returns no count.
CHARS_PER_TOKEN_ESTIMATE = 4


def estimate_tokens(text: str | None) -> int:
    """Estimated token count of ``text`` (ceil(chars / 4)), for when no count is returned."""
    return -(-len(text or "") // CHARS_PER_TOKEN_ESTIMATE)


def billable_characters(text: str | None) -> int:
    """Characters Google bills a text embedding for: UTF-8 code points, whitespace excluded."""
    return sum(1 for ch in text or "" if not ch.isspace())


def _record_unit_call(
    kind: str,
    model: str | None,
    units: float,
    *,
    provider: str | None,
    latency_seconds: float | None = None,
    extra: dict[str, Any] | None = None,
    step: StepRecord | None = None,
) -> str | None:
    step = step or _current_step.get()
    if step is None:
        return _unattributed(
            _record_unit_call, kind, model, units, provider=provider, latency_seconds=latency_seconds, extra=extra
        )
    call = LLMCall(
        requested_model=model or "",
        provider=_resolve_provider(provider, model, None),
        usage=TokenUsage(),
        cost=CostResult(cost_usd=0.0, priced=False, price_key=None),
        latency_seconds=latency_seconds,
        kind=kind,
        billed_units=float(units),
        extra=dict(extra or {}),
    )
    call.cost = cost_for_call(
        call.billed_model, call.usage, call.created_at, call.provider, None, kind=kind, units=units
    )
    step.add_call(call)
    return call.call_id


def record_embedding(
    model: str | None, texts: str | list[str], latency_seconds: float | None = None, *, provider: str | None = None
) -> None:
    """Record one embedding request (billed per character) on the current step. Never raises."""
    try:
        items = [texts] if isinstance(texts, str) else list(texts or [])
        chars = sum(billable_characters(t) for t in items)
        _record_unit_call(
            KIND_EMBEDDING,
            model,
            chars,
            provider=provider,
            latency_seconds=latency_seconds,
            extra={"texts": len(items)},
        )
    except Exception:
        logger.debug("Analytics: record_embedding failed", exc_info=True)


def record_cache_create(
    model: str | None, tokens: int, latency_seconds: float | None = None, *, provider: str | None = None
) -> None:
    """Record creating a context cache: its tokens are billed once at the input rate. Never raises."""
    try:
        record_llm_usage(
            model,
            TokenUsage(input_cache_write=non_negative_int(tokens)),
            latency_seconds,
            provider=provider,
            kind=KIND_CACHE_CREATE,
        )
    except Exception:
        logger.debug("Analytics: record_cache_create failed", exc_info=True)


def record_cache_storage(model: str | None, tokens: int, hours: float, *, provider: str | None = None) -> str | None:
    """Record storing ``tokens`` in a context cache for ``hours``. Returns the call id. Never raises.

    Recorded for the full TTL at creation; ``store.settle_cache_storage`` shortens it
    when the cache is deleted early.
    """
    try:
        tokens = non_negative_int(tokens)
        return _record_unit_call(
            KIND_CACHE_STORAGE,
            model,
            tokens * hours,
            provider=provider,
            extra={"cache_tokens": tokens, "storage_hours": round(hours, 6)},
        )
    except Exception:
        logger.debug("Analytics: record_cache_storage failed", exc_info=True)
        return None


UNATTRIBUTED_STEP = "unattributed_call"


def _standalone_db_path() -> str:
    from ..config import settings

    return settings.chat_history_db


def _unattributed(record: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Store a call made outside any tracked question instead of dropping it.

    Every Google charge must land somewhere: a call with no current step (new code
    path, thread started without ``bind_to_current_step``) is written at once as
    standalone spend, outside the per-question totals but reported by
    /pricing/status (``outside_totals``) and logged so the call site can be fixed.
    """
    logger.warning(
        "Analytics: LLM/embedding call outside a tracked question; stored as unattributed spend "
        "(fix the call site with track_node or bind_to_current_step)"
    )
    with StandaloneStep(UNATTRIBUTED_STEP):
        return record(*args, **kwargs)


class StandaloneStep:
    """Collect calls made outside any question (admin ingest) and store them on exit.

    They are kept under ``store.STANDALONE_TURN_ID`` so they never change the
    dashboard totals; /pricing/status reports them.
    """

    def __init__(self, name: str, db_path: str | None = None) -> None:
        self.step = StepRecord(
            step_id=uuid.uuid4().hex,
            step_order=0,
            step_name=name,
            created_at=utc_now_iso(),
            started=time.perf_counter(),
        )
        self._db_path = db_path
        self._token: Any = None

    def __enter__(self) -> StepRecord:
        self._token = _current_step.set(self.step)
        return self.step

    def __exit__(self, *exc: object) -> None:
        _current_step.reset(self._token)
        try:
            if not self.step.llm_calls:
                return
            from .store import write_standalone_calls

            db_path = self._db_path or _standalone_db_path()
            self.step.status = "success" if exc[0] is None else "error"
            write_standalone_calls(db_path, self.step.to_row(""))
        except Exception:
            logger.debug("Analytics: storing standalone calls failed", exc_info=True)


def record_llm_failure(
    model: str | None,
    error: BaseException | str,
    latency_seconds: float | None = None,
    *,
    provider: str | None = None,
) -> None:
    """Record an LLM call that raised. It has no tokens and no cost."""
    try:
        step = _current_step.get()
        if step is None:
            _unattributed(record_llm_failure, model, error, latency_seconds, provider=provider)
            return
        message = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        step.add_call(
            LLMCall(
                requested_model=model or "",
                provider=_resolve_provider(provider, model, None),
                usage=TokenUsage(),
                cost=CostResult(cost_usd=0.0, priced=True, price_key=None),
                latency_seconds=latency_seconds,
                status="error",
                error=message,
                kind=_call_kind.get() or KIND_LLM,
            )
        )
    except Exception:
        logger.debug("Analytics: record_llm_failure failed", exc_info=True)


def record_llm_response(
    model: str | None,
    response: Any,
    latency_seconds: float | None = None,
    *,
    provider: str | None = None,
) -> None:
    """Record usage and the answering model from any provider's response. Never raises."""
    try:
        info = read_response(response)
        record_llm_usage(
            model,
            info.usage,
            latency_seconds,
            response_model=info.response_model,
            provider=provider,
            service_tier=info.service_tier,
        )
    except Exception:
        logger.debug("Analytics: record_llm_response failed", exc_info=True)


def build_usage_callback(model: str, provider: str | None = None) -> Any:
    """LangChain callback that records usage for any LangChain chat model.

    The answering model is read from each message's ``response_metadata``.
    """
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
                            record_llm_response(model, message, latency, provider=provider)
            except Exception:
                logger.debug("Analytics: usage callback failed", exc_info=True)

        def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
            started = self._started.pop(run_id, None)
            record_llm_failure(
                model, error, None if started is None else time.perf_counter() - started, provider=provider
            )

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
        self.created_at = utc_now_iso()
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
        # Re-entrant: finish() builds records (which reads steps) while holding it.
        self._lock = threading.RLock()
        self._finished = False
        self._final: dict[str, Any] | None = None  # status inputs and latency frozen at finish
        writer_obj = self._get_writer()
        if writer_obj is not None and hasattr(writer_obj, "begin_turn"):
            try:
                writer_obj.begin_turn(self.turn_id)
            except Exception:
                logger.debug("Analytics: begin_turn failed", exc_info=True)

    def _get_writer(self) -> Any:
        if self._writer is None:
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
                    created_at=utc_now_iso(),
                    started=self._clock(),
                    owner=self,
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

    def _latency(self) -> float:
        if self._final is not None:
            return self._final["latency"]
        return round(max(0.0, self._clock() - self._started), 4)

    def build_records(
        self,
        error: BaseException | None = None,
        cancelled: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        steps = self.steps
        step_rows = [step.to_row(self.turn_id) for step in steps]
        totals = [step.totals() for step in steps]
        # Cache-write tokens are input that was not served from cache.
        uncached = sum(t.input_uncached + t.input_cache_write for t in totals)
        cached = sum(t.input_cached for t in totals)
        thinking = sum(t.output_thinking for t in totals)
        answer = sum(t.output_answer for t in totals)
        repaired = (
            any(s.step_name == "repair_sql" for s in steps) or non_negative_int(self._state.get("sql_repair_count")) > 0
        )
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
            "total_latency_seconds": self._latency(),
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
                if final_state:
                    self.observe_state(final_state)
                self._final = {"error": error, "cancelled": cancelled, "latency": self._latency()}
                self._finished = True
                return self._submit()
        except Exception:
            logger.warning("Analytics: failed to finish turn %s", self.turn_id, exc_info=True)
            return None

    def _submit(self) -> dict[str, Any] | None:
        """Build and queue the whole turn. Caller holds ``self._lock`` and the turn is finished."""
        final = self._final or {}
        turn, steps = self.build_records(error=final.get("error"), cancelled=bool(final.get("cancelled")))
        writer = self._get_writer()
        if writer is not None:
            writer.submit(turn, steps)
        return turn

    def call_added(self) -> None:
        """A step got a call. After finish (a background call), write the turn again."""
        try:
            with self._lock:
                if not self._finished:
                    return
                self._submit()
            logger.debug("Analytics: late call re-submitted turn %s", self.turn_id)
        except Exception:
            logger.debug("Analytics: re-submitting turn %s failed", self.turn_id, exc_info=True)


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
