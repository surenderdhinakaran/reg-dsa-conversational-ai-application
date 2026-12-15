"""Price engine: list prices from the maintained ``genai-prices`` database.

``genai-prices`` (https://github.com/pydantic/genai-prices, MIT) is a price
database plus calculator maintained by the Pydantic team. It is used here
because it already models what is hard to keep right by hand:

- price history: each call is priced with the rate in effect at its timestamp
  (e.g. Gemini 2.5 Pro's 1 Dec 2026 reroute pricing, OpenAI o3's price cut);
- long-context tiers (whole prompt at the higher rate above 200k tokens),
  cache read / cache write rates, and service tiers (flex / priority);
- model-name matching per provider, including AWS Bedrock regional ids.

Its data ships inside the package, so pricing works offline. When
``PRICING_ENGINE_REFRESH_HOURS`` > 0 a background task refreshes the data from
genai-prices.pydantic.dev; a failed refresh keeps the data already loaded.

The engine never raises into the caller and is consulted only after a
``manual`` price (see ``pricing.calculate_cost``). A model it does not know is
returned as ``None`` so the stored fallback prices (or "unpriced") apply.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from . import pricing
from .pricing import CostResult, ModelPrice, TokenUsage

logger = logging.getLogger(__name__)

# Our provider ids -> genai-prices provider ids. Unknown providers are left to
# genai-prices' own model matching.
_PROVIDER_IDS = {
    "google": "google",
    "openai": "openai",
    "anthropic": "anthropic",
    "aws_bedrock": "aws",
    "azure_openai": "azure",
}
# Providers genai-prices has no price list for. Its "google" data is the Gemini
# Developer API's, which differs from Vertex AI (e.g. the API's 1 Dec 2026 reroute
# pricing), so Vertex calls are priced from the stored price book instead.
_NOT_COVERED = {"google_vertex"}
# Service tiers that select a non-standard rate in genai-prices.
_TIER_CONTEXT = {"flex", "priority", "fast"}

_lock = threading.Lock()
_state: dict[str, Any] = {
    "enabled": False,
    "version": None,
    "refresh_hours": 0.0,
    "refresher_started": False,
    "last_error": None,
}
_updater: Any = None
_warned: set[str] = set()


def _version() -> str | None:
    try:
        from importlib.metadata import version

        return version("genai-prices")
    except Exception:
        return None


def _rate(value: Any, input_total: int) -> float | None:
    """USD per 1M tokens for a flat or tiered genai-prices price."""
    if value is None:
        return None
    tiers = getattr(value, "tiers", None)
    if tiers is None:
        return float(value)
    rate = value.base
    for tier in sorted(tiers, key=lambda t: t.start):
        if input_total > tier.start:
            rate = tier.price
    return float(rate)


def _usage(usage: TokenUsage) -> Any:
    from genai_prices import Usage

    # genai-prices: input_tokens is the TOTAL input (uncached + cache read + cache write);
    # thinking tokens are billed as output.
    return Usage(
        input_tokens=usage.input_total,
        cache_read_tokens=usage.input_cached or None,
        cache_write_tokens=usage.input_cache_write or None,
        output_tokens=usage.output_total,
    )


def _context(context: Mapping[str, str] | None) -> dict[str, str] | None:
    if not context:
        return None
    clean: dict[str, str] = {}
    tier = (context.get("service_tier") or "").strip().lower()
    if tier in _TIER_CONTEXT:
        clean["service_tier"] = tier
    if (context.get("processing") or "").strip().lower() == "batch":
        clean["processing"] = "batch"
    return clean or None


def price_call(
    model: str,
    usage: TokenUsage,
    at: str,
    provider: str | None,
    context: Mapping[str, str] | None,
    names: list[str],
) -> CostResult | None:
    """Price one call with genai-prices, trying each candidate name. None = unknown model."""
    from genai_prices import calc_price

    if (provider or "").lower() in _NOT_COVERED:
        return None
    timestamp = datetime.fromisoformat(at) if at else datetime.now(UTC)
    provider_id = _PROVIDER_IDS.get((provider or "").lower())
    price_context = _context(context)
    gp_usage = _usage(usage)
    result = None
    matched = None
    for name in names or [model]:
        for pid in dict.fromkeys((provider_id, None)):
            try:
                result = calc_price(
                    gp_usage,
                    model_ref=name,
                    provider_id=pid,
                    genai_request_timestamp=timestamp,
                    price_context=price_context,
                )
            except LookupError:
                continue
            matched = name
            break
        if result is not None:
            break
    if result is None:
        return None

    mp = result.model_price
    total_in = usage.input_total
    input_rate = _rate(getattr(mp, "input_mtok", None), total_in) or 0.0
    cached_rate = _rate(getattr(mp, "cache_read_mtok", None), total_in)
    write_rate = _rate(getattr(mp, "cache_write_mtok", None), total_in)
    output_rate = _rate(getattr(mp, "output_mtok", None), total_in) or 0.0
    cached_rate = input_rate if cached_rate is None else cached_rate
    write_rate = input_rate if write_rate is None else write_rate

    input_total_cost = float(result.input_price or Decimal(0))
    output_cost = float(result.output_price or Decimal(0))
    cached_cost = usage.input_cached * cached_rate / pricing.PER_MILLION
    write_cost = usage.input_cache_write * write_rate / pricing.PER_MILLION
    uncached_cost = max(0.0, input_total_cost - cached_cost - write_cost)
    source = f"genai-prices@{_state['version'] or '?'}"
    price = ModelPrice(
        input_uncached=input_rate,
        input_cached=cached_rate,
        output=output_rate,
        cache_write=write_rate,
        provider=result.provider.id,
        source=source,
    )
    return CostResult(
        cost_usd=float(result.total_price),
        priced=True,
        price_key=result.model.id or matched,
        price=price,
        input_cost_usd=uncached_cost,
        cached_input_cost_usd=cached_cost,
        cache_write_cost_usd=write_cost,
        output_cost_usd=output_cost,
        rates=(input_rate, cached_rate, output_rate),
    )


def _safe_price_call(*args: Any) -> CostResult | None:
    try:
        return price_call(*args)
    except Exception as exc:
        key = f"{type(exc).__name__}: {exc}"[:200]
        with _lock:
            first = key not in _warned
            _warned.add(key)
            _state["last_error"] = key
        if first:
            logger.warning("Pricing: price engine error (falling back to stored prices): %s", key)
        return None


def status() -> dict[str, Any]:
    info = dict(_state)
    try:
        from genai_prices import data_snapshot

        snapshot = data_snapshot.get_snapshot()
        info["data_from_auto_update"] = bool(getattr(snapshot, "from_auto_update", False))
        stamp = getattr(snapshot, "timestamp", None)
        info["data_timestamp"] = stamp.isoformat() if isinstance(stamp, datetime) else None
    except Exception:
        pass
    return info


def install(*, refresh_hours: float = 24.0) -> bool:
    """Make genai-prices the price engine. Returns False when the package is missing."""
    global _updater
    try:
        import genai_prices  # noqa: F401
    except ImportError:
        logger.warning("Pricing: genai-prices is not installed; using stored prices only")
        return False
    with _lock:
        _state.update(enabled=True, version=_version(), refresh_hours=refresh_hours)
    pricing.set_external_pricer(_safe_price_call, status)
    logger.info("Pricing: genai-prices %s installed as the price engine", _state["version"])
    if refresh_hours > 0 and _updater is None:
        try:
            from genai_prices import UpdatePrices

            _updater = UpdatePrices(update_interval=refresh_hours * 3600)
            _updater.start(wait=False)
            with _lock:
                _state["refresher_started"] = True
        except Exception as exc:
            with _lock:
                _state["last_error"] = f"refresh not started: {type(exc).__name__}: {exc}"
            logger.warning("Pricing: price data refresh not started; bundled data stays in use: %s", exc)
    return True


def uninstall() -> None:
    global _updater
    if _updater is not None:
        try:
            _updater.stop()
        except Exception:
            pass
        _updater = None
    pricing.set_external_pricer(None)
    with _lock:
        _state.update(enabled=False, refresher_started=False)


def start_default_engine() -> bool:
    """Install the engine from settings. Never raises."""
    try:
        from ..config import settings

        if not settings.pricing_engine_enabled:
            logger.info("Pricing: price engine disabled (PRICING_ENGINE_ENABLED=0)")
            return False
        return install(refresh_hours=settings.pricing_engine_refresh_hours)
    except Exception:
        logger.exception("Pricing: price engine could not start; using stored prices only")
        return False
