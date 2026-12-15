"""Provider-agnostic list-price cost calculation for LLM calls.

Prices are USD per 1M tokens. Where a price comes from, in order:

1. A ``manual`` price in the ``llm_model_prices`` table (contract / negotiated
   rates added through the API) always wins.
2. The price engine (``app/analytics/price_engine.py``, backed by the
   maintained ``genai-prices`` database): dated price history, long-context
   tiers, cache rates and service tiers for Google, OpenAI, Anthropic, AWS
   Bedrock, Azure and more. Installed at startup via ``set_external_pricer``.
3. Any other stored price (``catalog`` / ``seed``) as an offline fallback.

The table is held in a process-wide in-memory price book that every worker
reloads on a short interval (``app/analytics/price_registry.py``), so a price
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

A model with no price is reported as unpriced (cost 0.0, ``priced=False``)
rather than guessed; ``app/analytics/repricing.py`` fills those costs in as
soon as a price exists.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

PER_MILLION = 1_000_000
DEFAULT_LONG_CONTEXT_THRESHOLD = 200_000

SOURCE_MANUAL = "manual"
SOURCE_CATALOG = "catalog"
SOURCE_SEED = "seed"
_SOURCE_RANK = {SOURCE_MANUAL: 3, SOURCE_CATALOG: 2, SOURCE_SEED: 1}
_DEFAULT_RANK = 2  # sources such as a test fixture rank like the catalog


def source_rank(source: str | None) -> int:
    return _SOURCE_RANK.get((source or "").lower(), _DEFAULT_RANK)


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens. ``long_*`` apply when the prompt exceeds the threshold.

    ``cache_write`` is what providers such as Anthropic charge for writing a
    prompt cache; when unset, cache writes are billed at the uncached input rate.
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

_warned_models: set[str] = set()
_warn_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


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
    re.compile(r"@[\w.-]+$"),            # claude-3-5-sonnet@20240620 (Vertex)
    re.compile(r":\d+$"),                # Bedrock ...-v1:0
    re.compile(r"-v\d+$"),               # Bedrock ...-v1
    re.compile(r"-\d{4}-\d{2}-\d{2}$"),  # gpt-4o-2024-08-06
    re.compile(r"-\d{8}$"),              # claude-3-5-sonnet-20240620
    re.compile(r"-\d{3}$"),              # gemini-2.5-flash-001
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
        if not key:
            continue
        price = replace(price, effective_from=to_utc_iso(price.effective_from))
        versions.setdefault(key, []).append(price)
    return versions


def _install(versions: dict[str, list[ModelPrice]], aliases: Mapping[str, str], source: str) -> None:
    with _book.lock:
        _book.versions = versions
        _book.aliases = {normalize_model_name(a): normalize_model_name(m) for a, m in aliases.items() if a and m}
        _book.source = source
        _book.fetched_at = _now_iso()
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
    logger.debug("Pricing: loaded %d models (%d versions) from %s",
                 len(versions), sum(len(v) for v in versions.values()), source)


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
        _book.last_attempt_at = _now_iso()
        if next_refresh_at is not None:
            _book.next_refresh_at = next_refresh_at
        if error is not None:
            _book.last_error = error
        if catalog_ok:
            _book.catalog_fetched_at = _book.last_attempt_at
            _book.last_error = None


# --------------------------------------------------------------------------- lookup


def _pick(versions: list[ModelPrice], at: str | None) -> ModelPrice | None:
    effective = [v for v in versions if v.effective_from is None or at is None or v.effective_from <= at]
    if not effective:
        return None
    return max(effective, key=lambda v: (source_rank(v.source), v.effective_from or "", v.price_id or 0))


def current_prices() -> dict[str, ModelPrice]:
    """The price each model has right now."""
    now = _now_iso()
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
    """Versions for ``provider`` (plus provider-less ones) when it has any, else all.

    The same model name can be billed differently per platform (Gemini on Vertex AI
    vs the Gemini Developer API), so a platform's own prices win when stored.
    """
    if not provider:
        return versions
    own = [v for v in versions if (v.provider or "").lower() == provider.lower()]
    if not own:
        return versions
    return own + [v for v in versions if not v.provider]


def resolve_price(
    model: str | None, at: str | datetime | None = None, *, provider: str | None = None
) -> tuple[str | None, ModelPrice | None]:
    """Match a model name to the price in effect at ``at`` (default: now) for ``provider``."""
    candidates = model_name_candidates(model)
    if not candidates:
        return None, None
    when = to_utc_iso(at) if at is not None else _now_iso()
    with _book.lock:
        versions = _book.versions
        aliases = _book.aliases
    for name in candidates:
        for key in (name, aliases.get(name)):
            if key and key in versions:
                price = _pick(_for_provider(versions[key], provider), when)
                if price is not None:
                    return key, price
    return None, None


# (model, usage, at ISO, provider, price context, candidate names) -> priced CostResult or None
ExternalPricer = Callable[
    [str, TokenUsage, str, "str | None", "Mapping[str, str] | None", "list[str]"], "CostResult | None"
]
_external_pricer: ExternalPricer | None = None
_external_status: Callable[[], dict[str, Any]] | None = None


def set_external_pricer(
    pricer: ExternalPricer | None, status: Callable[[], dict[str, Any]] | None = None
) -> None:
    """Install (or remove) the price engine consulted after manual prices."""
    global _external_pricer, _external_status
    _external_pricer = pricer
    _external_status = status if pricer is not None else None
    with _warn_lock:
        _warned_models.clear()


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


def calculate_cost(
    model: str | None,
    usage: TokenUsage,
    at: str | datetime | None = None,
    *,
    provider: str | None = None,
    context: Mapping[str, str] | None = None,
) -> CostResult:
    """Cost of one call: manual price, else the price engine, else any stored price."""
    when = to_utc_iso(at) if at is not None else _now_iso()
    key, price = resolve_price(model, when, provider=provider)
    if price is not None and source_rank(price.source) >= _SOURCE_RANK[SOURCE_MANUAL]:
        return _book_cost(key, price, usage)
    pricer = _external_pricer
    if pricer is not None and model:
        try:
            external = pricer(model, usage, when, provider, context, lookup_names(model))
        except Exception:
            logger.debug("Pricing: price engine failed for %s", model, exc_info=True)
            external = None
        if external is not None and external.priced:
            return external
    if price is None:
        if model and usage.total:
            with _warn_lock:
                first = model not in _warned_models
                _warned_models.add(model)
            if first:
                logger.warning("Analytics: no list price for model=%s; recorded as unpriced until one is added", model)
        return CostResult(cost_usd=0.0, priced=False, price_key=None)
    return _book_cost(key, price, usage)


def effective_price(
    model: str | None, *, provider: str | None = None, at: str | datetime | None = None
) -> tuple[str | None, ModelPrice | None]:
    """The base price that would apply to a small call to ``model`` now (for display)."""
    result = calculate_cost(model, TokenUsage(input_uncached=1), at, provider=provider)
    return result.price_key, result.price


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
            "engine": _external_status() if _external_status is not None else None,
            "models": [price_to_dict(name, p) for name, p in sorted(prices.items())],
        }
