"""Provider-agnostic list-price cost calculation for LLM calls.

Prices are USD per 1M tokens. Where a price comes from, in order:

1. ``manual``: a price added through the admin API (contract / negotiated rates,
   or a correction). Always wins.
2. ``catalog``: Google's official list price, read daily from the Cloud Billing
   Catalog API (``catalog.py``) and stored as a new dated
   version whenever it changes.
3. ``seed``: the bundled defaults in ``default_model_prices.json``, so a server
   without Billing API access still prices calls.

All three live in the ``llm_model_prices`` table, per provider: the same model
name can be billed differently on Vertex AI (``google_vertex``) and the Gemini
Developer API (``google``).

The table is held in a process-wide in-memory price book that every worker
reloads on a short interval (``sync.py``), so a price
added through the API reaches all workers without a restart.

Price versions
    A model can have several prices over time. Each version has an
    ``effective_from`` timestamp and a ``source``. For a call made at time T
    the price used is, among versions effective at T, the one with the
    highest source rank (``manual`` > ``catalog`` > ``seed``), then the latest
    ``effective_from``. A new price therefore never changes the cost of calls
    made before it took effect.

Model names
    Cost follows the model that *answered* (``response_model``), not the one
    requested. Names are matched exactly first, then through aliases, then
    with version decorations removed (``-001``, ``-2024-08-06``, ``@20240620``,
    Bedrock ``us.anthropic.…-v1:0``). Distinct sibling models
    (``gemini-2.5-flash-lite`` vs ``gemini-2.5-flash``) never match each other.

Providers
    A call is priced only with its own provider's prices (plus provider-less
    ones). A Vertex AI call is never priced with Gemini Developer API rates or
    the other way round: it stays unpriced until its own price exists.

Call kinds
    Besides chat requests (``llm``) the bill has lines that are not "tokens in,
    tokens out": embeddings (billed per 1M characters for Google's text
    embedding models), context-cache creation (input tokens at the input rate)
    and context-cache storage (token-hours at ``storage_per_million_hour``).
    ``cost_for_call`` prices each kind from the same price row.

A model with no price is reported as unpriced (cost 0.0, ``priced=False``)
rather than guessed; ``repricing.py`` fills those costs in as
soon as a price exists.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from ..db import utc_now_iso

logger = logging.getLogger(__name__)

PER_MILLION = 1_000_000
DEFAULT_LONG_CONTEXT_THRESHOLD = 200_000

SOURCE_MANUAL = "manual"
SOURCE_CATALOG = "catalog"
SOURCE_SEED = "seed"

# Call kinds stored in chatbot_llm_call_analytics.call_kind.
KIND_LLM = "llm"
KIND_PROFILE_REFRESH = "profile_refresh"
KIND_EMBEDDING = "embedding"
KIND_CACHE_CREATE = "cache_create"
KIND_CACHE_STORAGE = "cache_storage"
CALL_KINDS = (KIND_LLM, KIND_PROFILE_REFRESH, KIND_EMBEDDING, KIND_CACHE_CREATE, KIND_CACHE_STORAGE)

# Rough characters per Gemini token, used only when Google returns no token count
# (token-billed embeddings, a context cache created without usage metadata).
CHARS_PER_TOKEN_ESTIMATE = 4
UNIT_TOKEN = "token"
UNIT_CHARACTER = "character"
BILLING_UNITS = (UNIT_TOKEN, UNIT_CHARACTER)
_SOURCE_RANK = {SOURCE_MANUAL: 3, SOURCE_CATALOG: 2, SOURCE_SEED: 1}
_DEFAULT_RANK = 2  # sources such as a test fixture rank like the catalog


def source_rank(source: str | None) -> int:
    return _SOURCE_RANK.get((source or "").lower(), _DEFAULT_RANK)


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M billing units. ``long_*`` apply when the prompt exceeds the threshold.

    ``billing_unit`` is ``token`` for chat models and ``character`` for models
    billed per character (Google's text embedding models).
    ``cache_write`` is what providers such as Anthropic charge for writing a
    prompt cache; when unset, cache writes are billed at the uncached input rate.
    ``storage_per_million_hour`` is the context-cache storage rate (USD per 1M
    token-hours). ``effective_to`` ends a version (exclusive); None = open-ended.
    """

    input_uncached: float
    input_cached: float
    output: float
    long_input_uncached: float | None = None
    long_input_cached: float | None = None
    long_output: float | None = None
    long_context_threshold: int = DEFAULT_LONG_CONTEXT_THRESHOLD
    cache_write: float | None = None
    provider: str | None = None
    source: str | None = None
    effective_from: str | None = None  # ISO-8601 UTC; None = applies to all time
    price_id: int | None = None
    currency: str = "USD"
    effective_to: str | None = None  # ISO-8601 UTC, exclusive; None = no end
    storage_per_million_hour: float | None = None
    billing_unit: str = UNIT_TOKEN

    @property
    def has_long_context(self) -> bool:
        return self.long_input_uncached is not None

    def rates_for(self, prompt_tokens: int) -> tuple[float, float, float]:
        """(uncached input, cached input, output) for a prompt of this size."""
        if prompt_tokens > self.long_context_threshold and self.long_input_uncached is not None:
            return (
                self.long_input_uncached,
                self.long_input_cached if self.long_input_cached is not None else self.input_cached,
                self.long_output if self.long_output is not None else self.output,
            )
        return self.input_uncached, self.input_cached, self.output

    def cache_write_rate(self, prompt_tokens: int) -> float:
        if self.cache_write is not None:
            return self.cache_write
        return self.rates_for(prompt_tokens)[0]


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one LLM call.

    ``input_uncached`` excludes cached and cache-write tokens, so the four input
    and output fields never overlap.
    """

    input_uncached: int = 0
    input_cached: int = 0
    output_thinking: int = 0
    output_answer: int = 0
    input_cache_write: int = 0

    @property
    def input_total(self) -> int:
        return self.input_uncached + self.input_cached + self.input_cache_write

    @property
    def output_total(self) -> int:
        return self.output_thinking + self.output_answer

    @property
    def total(self) -> int:
        return self.input_total + self.output_total


@dataclass(frozen=True)
class CostResult:
    cost_usd: float
    priced: bool
    price_key: str | None
    price: ModelPrice | None = None
    input_cost_usd: float = 0.0
    cached_input_cost_usd: float = 0.0
    cache_write_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    rates: tuple[float, float, float] | None = None  # (input, cached input, output) actually applied
    source: str | None = None  # set when no price row applies, e.g. "provisioned_throughput"
    unit_price_per_million: float | None = None  # embedding / cache-storage rate actually applied
    estimated: bool = False  # cost uses an estimated quantity (no count returned by Google)

    def price_snapshot(self) -> dict[str, Any] | None:
        """The exact rates used, stored with the call so its cost can always be explained."""
        if self.price is None or self.rates is None:
            return {"source": self.source} if self.source else None
        return {
            "price_id": self.price.price_id,
            "price_key": self.price_key,
            "source": self.price.source,
            "provider": self.price.provider,
            "effective_from": self.price.effective_from,
            "currency": self.price.currency,
            "input_per_million": self.rates[0],
            "cached_input_per_million": self.rates[1],
            "output_per_million": self.rates[2],
            **(
                {"unit_price_per_million": self.unit_price_per_million}
                if self.unit_price_per_million is not None
                else {}
            ),
            **({"estimated": True} if self.estimated else {}),
        }


@dataclass
class _PriceBook:
    """Process-wide, in-memory prices. Replaced as a whole on each reload."""

    versions: dict[str, list[ModelPrice]] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    source: str | None = None
    fetched_at: str | None = None
    last_error: str | None = None
    last_attempt_at: str | None = None
    next_refresh_at: str | None = None
    catalog_fetched_at: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


_book = _PriceBook()

_warned_models: set[tuple[str, str]] = set()
_warn_lock = threading.Lock()


def to_utc_iso(value: str | datetime | None) -> str | None:
    """Normalize a date or timestamp to a comparable ISO-8601 UTC string."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


# --------------------------------------------------------------------------- names


_PATH_PREFIX_RE = re.compile(r"^.*/")
_REGION_PREFIX_RE = re.compile(r"^(us|eu|apac|global|us-gov|ca|jp|au)\.")
_VENDOR_PREFIX_RE = re.compile(r"^(anthropic|amazon|meta|mistral|cohere|ai21|deepseek|qwen|openai|writer|google)\.")
_VERSION_SUFFIX_RES = (
    re.compile(r"@[\w.-]+$"),  # claude-3-5-sonnet@20240620 (Vertex)
    re.compile(r":\d+$"),  # Bedrock ...-v1:0
    re.compile(r"-v\d+$"),  # Bedrock ...-v1
    re.compile(r"-\d{4}-\d{2}-\d{2}$"),  # gpt-4o-2024-08-06
    re.compile(r"-\d{8}$"),  # claude-3-5-sonnet-20240620
    re.compile(r"-\d{3}$"),  # gemini-2.5-flash-001
)


def normalize_model_name(model: str | None) -> str:
    """Lower-case and strip resource paths: 'publishers/google/models/gemini-2.5-pro' -> 'gemini-2.5-pro'."""
    name = (model or "").strip().lower()
    return _PATH_PREFIX_RE.sub("", name)


def model_name_candidates(model: str | None) -> list[str]:
    """Names to try for a price, most specific first."""
    name = normalize_model_name(model)
    if not name:
        return []
    candidates = [name]
    stripped = _VENDOR_PREFIX_RE.sub("", _REGION_PREFIX_RE.sub("", name))
    if stripped != name:
        candidates.append(stripped)
    current = stripped
    changed = True
    while changed:
        changed = False
        for pattern in _VERSION_SUFFIX_RES:
            shorter = pattern.sub("", current)
            if shorter != current and shorter:
                current = shorter
                candidates.append(current)
                changed = True
    return list(dict.fromkeys(candidates))


# --------------------------------------------------------------------------- book maintenance


def _group(prices: Iterable[tuple[str, ModelPrice]]) -> dict[str, list[ModelPrice]]:
    versions: dict[str, list[ModelPrice]] = {}
    for model, price in prices:
        key = normalize_model_name(model)
        if key:
            versions.setdefault(key, []).append(
                replace(
                    price,
                    effective_from=to_utc_iso(price.effective_from),
                    effective_to=to_utc_iso(price.effective_to),
                )
            )
    return versions


def _install(versions: dict[str, list[ModelPrice]], aliases: Mapping[str, str], source: str) -> None:
    with _book.lock:
        _book.versions = versions
        _book.aliases = {normalize_model_name(a): normalize_model_name(m) for a, m in aliases.items() if a and m}
        _book.source = source
        _book.fetched_at = utc_now_iso()
        _book.last_error = None
    with _warn_lock:
        _warned_models.clear()


def install_prices(prices: Mapping[str, ModelPrice], *, source: str) -> None:
    """Replace the whole book with one price per model, valid for all time."""
    versions = _group((model, replace(price, source=price.source or source)) for model, price in prices.items())
    _install(versions, {}, source)
    logger.info("Pricing: installed %d model prices from %s: %s", len(versions), source, sorted(versions))


def install_price_versions(
    prices: Iterable[tuple[str, ModelPrice]],
    *,
    aliases: Mapping[str, str] | None = None,
    source: str,
) -> None:
    """Replace the whole book with dated price versions (from the registry table)."""
    versions = _group(prices)
    _install(versions, aliases or {}, source)
    logger.debug(
        "Pricing: loaded %d models (%d versions) from %s", len(versions), sum(len(v) for v in versions.values()), source
    )


def clear_prices() -> None:
    """Empty the price book (used by tests and on explicit reset)."""
    with _book.lock:
        _book.versions = {}
        _book.aliases = {}
        _book.source = None
        _book.fetched_at = None


def note_refresh_attempt(*, error: str | None, next_refresh_at: str | None, catalog_ok: bool = False) -> None:
    """Record the outcome of a catalog refresh attempt for the status endpoint."""
    with _book.lock:
        _book.last_attempt_at = utc_now_iso()
        if next_refresh_at is not None:
            _book.next_refresh_at = next_refresh_at
        if error is not None:
            _book.last_error = error
        if catalog_ok:
            _book.catalog_fetched_at = _book.last_attempt_at
            _book.last_error = None


# --------------------------------------------------------------------------- lookup


def _in_effect(v: ModelPrice, at: str | None) -> bool:
    if at is None:
        return v.effective_to is None
    started = v.effective_from is None or v.effective_from <= at
    return started and (v.effective_to is None or at < v.effective_to)


def _pick(versions: list[ModelPrice], at: str | None) -> ModelPrice | None:
    effective = [v for v in versions if _in_effect(v, at)]
    if not effective:
        return None
    return max(effective, key=lambda v: (source_rank(v.source), v.effective_from or "", v.price_id or 0))


def current_prices() -> dict[str, ModelPrice]:
    """The price each model has right now."""
    now = utc_now_iso()
    with _book.lock:
        versions = dict(_book.versions)
    return {model: price for model, vs in versions.items() if (price := _pick(vs, now)) is not None}


def known_models() -> list[str]:
    with _book.lock:
        return sorted(_book.versions)


def has_prices() -> bool:
    with _book.lock:
        return bool(_book.versions)


def _for_provider(versions: list[ModelPrice], provider: str | None) -> list[ModelPrice]:
    """Versions for ``provider`` plus provider-less ones; never another provider's.

    The same model name is billed differently per platform (Gemini on Vertex AI
    vs the Gemini Developer API). Borrowing the other platform's price would
    give a confident but wrong cost, so a call without its own provider's price
    stays unpriced (and visible on /pricing/status) until one is added.
    """
    if not provider:
        return versions
    wanted = provider.lower()
    return [v for v in versions if not v.provider or v.provider.lower() == wanted]


def resolve_price(
    model: str | None,
    at: str | datetime | None = None,
    *,
    provider: str | None = None,
    where: Callable[[ModelPrice], bool] | None = None,
) -> tuple[str | None, ModelPrice | None]:
    """Match a model name to the price in effect at ``at`` (default: now) for ``provider``.

    ``where`` limits the versions considered, e.g. to those carrying a storage rate.
    """
    candidates = model_name_candidates(model)
    if not candidates:
        return None, None
    when = to_utc_iso(at) if at is not None else utc_now_iso()
    with _book.lock:
        versions = _book.versions
        aliases = _book.aliases
    for name in candidates:
        for key in (name, aliases.get(name)):
            if key and key in versions:
                eligible = _for_provider(versions[key], provider)
                if where is not None:
                    eligible = [v for v in eligible if where(v)]
                price = _pick(eligible, when)
                if price is not None:
                    return key, price
    return None, None


def lookup_names(model: str | None) -> list[str]:
    """Candidate names for ``model``, each followed by its alias target if it has one."""
    with _book.lock:
        aliases = _book.aliases
    names: list[str] = []
    for name in model_name_candidates(model):
        names.append(name)
        if name in aliases:
            names.append(aliases[name])
    return list(dict.fromkeys(names))


def _book_cost(key: str | None, price: ModelPrice, usage: TokenUsage) -> CostResult:
    uncached_rate, cached_rate, output_rate = price.rates_for(usage.input_total)
    input_cost = usage.input_uncached * uncached_rate / PER_MILLION
    cached_cost = usage.input_cached * cached_rate / PER_MILLION
    write_cost = usage.input_cache_write * price.cache_write_rate(usage.input_total) / PER_MILLION
    output_cost = usage.output_total * output_rate / PER_MILLION
    return CostResult(
        cost_usd=input_cost + cached_cost + write_cost + output_cost,
        priced=True,
        price_key=key,
        price=price,
        input_cost_usd=input_cost,
        cached_input_cost_usd=cached_cost,
        cache_write_cost_usd=write_cost,
        output_cost_usd=output_cost,
        rates=(uncached_rate, cached_rate, output_rate),
    )


def _warn_unpriced(model: str, why: str) -> None:
    with _warn_lock:
        first = (model, why) not in _warned_models
        _warned_models.add((model, why))
    if first:
        logger.warning("Analytics: %s for model=%s; recorded as unpriced until one is added", why, model)


def calculate_cost(
    model: str | None,
    usage: TokenUsage,
    at: str | datetime | None = None,
    *,
    provider: str | None = None,
    context: Mapping[str, str] | None = None,
) -> CostResult:
    """Cost of one token-billed call from the price in effect at ``at`` for ``provider``.

    In-memory lookup only (no I/O), so it is safe on the chat path. List prices
    are standard (on-demand) tier rates; ``context`` is accepted for callers
    but does not change the rate (see ``NON_STANDARD_TIERS``).
    """
    when = to_utc_iso(at) if at is not None else utc_now_iso()
    key, price = resolve_price(model, when, provider=provider)
    if price is None:
        if model and usage.total:
            _warn_unpriced(model, "no list price")
        return CostResult(cost_usd=0.0, priced=False, price_key=None)
    if price.billing_unit != UNIT_TOKEN:
        if model and usage.total:
            _warn_unpriced(model, f"price is per {price.billing_unit}, not per token")
        return CostResult(cost_usd=0.0, priced=False, price_key=key)
    return _book_cost(key, price, usage)


def _unit_cost(key: str | None, price: ModelPrice, units: float, rate: float) -> CostResult:
    cost = units * rate / PER_MILLION
    return CostResult(
        cost_usd=cost,
        priced=True,
        price_key=key,
        price=price,
        input_cost_usd=cost,
        rates=(price.input_uncached, price.input_cached, price.output),
        unit_price_per_million=rate,
    )


def calculate_unit_cost(
    model: str | None,
    kind: str,
    units: float,
    at: str | datetime | None = None,
    *,
    provider: str | None = None,
) -> CostResult:
    """Cost of a call billed by units other than tokens.

    - ``embedding``: ``units`` characters at the input rate of a per-character price
      (or, for a per-token price, an estimated ceil(characters / 4) tokens).
    - ``cache_storage``: ``units`` token-hours at ``storage_per_million_hour``.
    """
    when = to_utc_iso(at) if at is not None else utc_now_iso()
    # The catalog does not carry storage rates, so storage takes the best version that has one.
    where = (lambda v: v.storage_per_million_hour is not None) if kind == KIND_CACHE_STORAGE else None
    key, price = resolve_price(model, when, provider=provider, where=where)
    if price is None:
        if model and units:
            _warn_unpriced(model, f"no {kind} price")
        return CostResult(cost_usd=0.0, priced=False, price_key=None)
    if kind == KIND_EMBEDDING:
        if price.billing_unit == UNIT_CHARACTER:
            return _unit_cost(key, price, units, price.input_uncached)
        # Gemini embedding models are billed per token, and the embeddings client
        # returns no token count: estimate tokens from the characters sent.
        tokens = math.ceil(units / CHARS_PER_TOKEN_ESTIMATE)
        return replace(_unit_cost(key, price, tokens, price.input_uncached), estimated=True)
    if kind == KIND_CACHE_STORAGE:
        if price.storage_per_million_hour is None:
            if units:
                _warn_unpriced(model or "", "no context-cache storage price")
            return CostResult(cost_usd=0.0, priced=False, price_key=key)
        return _unit_cost(key, price, units, price.storage_per_million_hour)
    raise ValueError(f"{kind} calls are billed per token")


PROVISIONED = "provisioned"
# Tiers billed at rates other than the standard list price (flex/batch are
# cheaper, priority dearer). Calls on them are priced at the standard rate and
# counted on /pricing/status so the gap is visible instead of silent.
NON_STANDARD_TIERS = frozenset({"flex", "priority", "batch", "offpeak"})


def cost_for_call(
    billed_model: str | None,
    usage: TokenUsage,
    at: str | None,
    provider: str | None,
    service_tier: str | None,
    *,
    kind: str | None = None,
    units: float = 0.0,
) -> CostResult:
    """Cost of a recorded call, honouring its billing tier and kind.

    Provisioned-throughput calls run on prepaid capacity and are not billed per
    token, so they cost 0 here (marked ``provisioned_throughput``). Embedding and
    cache-storage calls are priced on ``units`` (characters / token-hours).
    """
    if kind in (KIND_EMBEDDING, KIND_CACHE_STORAGE):
        return calculate_unit_cost(billed_model, kind, units, at, provider=provider)
    if service_tier == PROVISIONED:
        return CostResult(cost_usd=0.0, priced=True, price_key=None, source="provisioned_throughput")
    context = {"service_tier": service_tier} if service_tier else None
    return calculate_cost(billed_model, usage, at, provider=provider, context=context)


def effective_price(
    model: str | None, *, provider: str | None = None, at: str | datetime | None = None
) -> tuple[str | None, ModelPrice | None]:
    """The base price that would apply to a small call to ``model`` now (for display)."""
    return resolve_price(model, at, provider=provider)


# --------------------------------------------------------------------------- status


def price_to_dict(model: str, p: ModelPrice) -> dict[str, Any]:
    return {
        "model": model,
        "provider": p.provider,
        "source": p.source,
        "effective_from": p.effective_from,
        "price_id": p.price_id,
        "currency": p.currency,
        "input_per_million": p.input_uncached,
        "cached_input_per_million": p.input_cached,
        "output_per_million": p.output,
        "cache_write_per_million": p.cache_write,
        "long_context_threshold": p.long_context_threshold if p.has_long_context else None,
        "long_input_per_million": p.long_input_uncached,
        "long_cached_input_per_million": p.long_input_cached,
        "long_output_per_million": p.long_output,
        "effective_to": p.effective_to,
        "storage_per_million_hour": p.storage_per_million_hour,
        "billing_unit": p.billing_unit,
    }


def price_status() -> dict[str, Any]:
    prices = current_prices()
    with _book.lock:
        return {
            "loaded": bool(_book.versions),
            "source": _book.source,
            "fetched_at": _book.fetched_at,
            "catalog_fetched_at": _book.catalog_fetched_at,
            "last_attempt_at": _book.last_attempt_at,
            "next_refresh_at": _book.next_refresh_at,
            "last_error": _book.last_error,
            "aliases": dict(sorted(_book.aliases.items())),
            "models": [price_to_dict(name, p) for name, p in sorted(prices.items())],
        }
