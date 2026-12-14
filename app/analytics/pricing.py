"""List-price cost calculation for Gemini calls.

Prices are USD per 1M tokens and live only in memory, in a process-wide price
book. ``app/analytics/price_catalog.py`` fills the book from Google's Cloud
Billing Catalog API at startup and refreshes it daily. Nothing is hard-coded and
no price is stored on disk: each LLM call's cost is computed when the call
happens and that cost is what gets stored.

Thinking and answer tokens are billed at the same output rate. Prompts larger
than a model's long-context threshold (200k tokens for Gemini 2.5 Pro) use the
long-context rates when the catalog publishes them.

A model the book has no price for is reported as unpriced (cost 0.0,
``priced=False``) rather than guessed. ``app/analytics/repricing.py`` fills in
those costs once prices are available.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

PER_MILLION = 1_000_000
DEFAULT_LONG_CONTEXT_THRESHOLD = 200_000


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens. ``long_*`` apply when the prompt exceeds the threshold."""

    input_uncached: float
    input_cached: float
    output: float
    long_input_uncached: float | None = None
    long_input_cached: float | None = None
    long_output: float | None = None
    long_context_threshold: int = DEFAULT_LONG_CONTEXT_THRESHOLD

    def rates_for(self, prompt_tokens: int) -> tuple[float, float, float]:
        """(uncached input, cached input, output) for a prompt of this size."""
        if prompt_tokens > self.long_context_threshold and self.long_input_uncached is not None:
            return (
                self.long_input_uncached,
                self.long_input_cached if self.long_input_cached is not None else self.input_cached,
                self.long_output if self.long_output is not None else self.output,
            )
        return self.input_uncached, self.input_cached, self.output


@dataclass(frozen=True)
class TokenUsage:
    """Token counts for one LLM call. ``input_uncached`` excludes cached tokens."""

    input_uncached: int = 0
    input_cached: int = 0
    output_thinking: int = 0
    output_answer: int = 0

    @property
    def input_total(self) -> int:
        return self.input_uncached + self.input_cached

    @property
    def total(self) -> int:
        return self.input_uncached + self.input_cached + self.output_thinking + self.output_answer


@dataclass(frozen=True)
class CostResult:
    cost_usd: float
    priced: bool
    price_key: str | None


@dataclass
class _PriceBook:
    """Process-wide, in-memory prices. Replaced as a whole on each refresh."""

    prices: dict[str, ModelPrice] = field(default_factory=dict)
    source: str | None = None
    fetched_at: str | None = None
    last_error: str | None = None
    last_attempt_at: str | None = None
    next_refresh_at: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


_book = _PriceBook()

_warned_models: set[str] = set()
_warn_lock = threading.Lock()


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def install_prices(prices: Mapping[str, ModelPrice], *, source: str) -> None:
    """Replace the whole price book. Keys are normalized model names."""
    normalized = {normalize_model_name(k): v for k, v in prices.items() if normalize_model_name(k)}
    with _book.lock:
        _book.prices = normalized
        _book.source = source
        _book.fetched_at = _now_iso()
        _book.last_error = None
    with _warn_lock:
        _warned_models.clear()
    logger.info("Pricing: installed %d model prices from %s: %s", len(normalized), source, sorted(normalized))


def clear_prices() -> None:
    """Empty the price book (used by tests and on explicit reset)."""
    with _book.lock:
        _book.prices = {}
        _book.source = None
        _book.fetched_at = None


def note_refresh_attempt(*, error: str | None, next_refresh_at: str | None) -> None:
    """Record the outcome of a refresh attempt for the status endpoint."""
    with _book.lock:
        _book.last_attempt_at = _now_iso()
        _book.next_refresh_at = next_refresh_at
        if error is not None:
            _book.last_error = error


def current_prices() -> dict[str, ModelPrice]:
    with _book.lock:
        return dict(_book.prices)


def known_models() -> list[str]:
    with _book.lock:
        return sorted(_book.prices)


def has_prices() -> bool:
    with _book.lock:
        return bool(_book.prices)


def price_status() -> dict[str, Any]:
    with _book.lock:
        return {
            "loaded": bool(_book.prices),
            "source": _book.source,
            "fetched_at": _book.fetched_at,
            "last_attempt_at": _book.last_attempt_at,
            "next_refresh_at": _book.next_refresh_at,
            "last_error": _book.last_error,
            "models": [
                {
                    "model": name,
                    "input_per_million": p.input_uncached,
                    "cached_input_per_million": p.input_cached,
                    "output_per_million": p.output,
                    "long_context_threshold": p.long_context_threshold if p.long_input_uncached is not None else None,
                    "long_input_per_million": p.long_input_uncached,
                    "long_output_per_million": p.long_output,
                }
                for name, p in sorted(_book.prices.items())
            ],
        }


def normalize_model_name(model: str | None) -> str:
    """Strip resource prefixes so 'publishers/google/models/gemini-2.5-pro' -> 'gemini-2.5-pro'."""
    name = (model or "").strip().lower()
    return name.rsplit("/", 1)[-1]


def resolve_price(model: str | None) -> tuple[str | None, ModelPrice | None]:
    """Match a model name to a price entry.

    Exact names win; otherwise a versioned variant such as 'gemini-2.5-flash-001'
    matches its base. A distinct sibling model ('gemini-2.5-flash-lite') does not.
    """
    name = normalize_model_name(model)
    if not name:
        return None, None
    prices = current_prices()
    if name in prices:
        return name, prices[name]
    for key, price in prices.items():
        suffix = name[len(key):]
        if name.startswith(key + "-") and suffix[1:].isdigit():
            return key, price
    return None, None


def calculate_cost(model: str | None, usage: TokenUsage) -> CostResult:
    key, price = resolve_price(model)
    if price is None:
        if model and usage.total:
            with _warn_lock:
                first = model not in _warned_models
                _warned_models.add(model)
            if first:
                logger.warning("Analytics: no list price for model=%s yet; recorded as unpriced", model)
        return CostResult(cost_usd=0.0, priced=False, price_key=None)
    uncached_rate, cached_rate, output_rate = price.rates_for(usage.input_total)
    cost = (
        usage.input_uncached * uncached_rate
        + usage.input_cached * cached_rate
        + (usage.output_thinking + usage.output_answer) * output_rate
    ) / PER_MILLION
    return CostResult(cost_usd=cost, priced=True, price_key=key)
