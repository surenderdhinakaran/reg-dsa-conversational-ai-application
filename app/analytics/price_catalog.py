"""Optional source of Gemini list prices: Google's Cloud Billing Catalog API.

This is one of three price sources (see ``price_registry.py``). Prices it finds
are stored as ``catalog`` versions in ``llm_model_prices`` (only when they
changed), so a VM without Billing API access simply keeps using seed and
manual prices instead of showing $0.

How it works:
- ``fetch_catalog_prices`` lists the billing services, picks the ones named in
  ``PRICING_CATALOG_SERVICES`` (default "Gemini API" and "Vertex AI"), pages
  through their SKUs and turns the Gemini text-token SKUs into ``ModelPrice``
  entries (input, cached input, output, and long-context variants).
- ``PriceRefresher`` runs that fetch on a daemon thread: once at startup, then
  every ``PRICING_REFRESH_HOURS``. A failed fetch keeps the prices already in
  memory and retries after 1, 2, 4 ... minutes, capped at 1 hour. After every
  successful fetch it reprices analytics steps recorded while no price was
  known (``app/analytics/repricing.py``).

Prices are never fetched on a chat request and never written to disk.

SKU matching reads the SKU description, which Google may reword. A model whose
SKUs stop matching simply becomes unpriced (logged, visible at
``/analytics/pricing/status``) instead of getting a guessed price.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from .pricing import ModelPrice, install_prices, note_refresh_attempt

logger = logging.getLogger(__name__)

CATALOG_BASE_URL = "https://cloudbilling.googleapis.com/v1"
_PAGE_SIZE = 5000
_MAX_PAGES = 50
_BILLING_SCOPE = "https://www.googleapis.com/auth/cloud-billing.readonly"

# "Gemini 2.5 Flash", "Gemini 2.5 Flash-Lite", "Gemini 2.5 Pro", "Gemini 3 Pro" ...
_MODEL_RE = re.compile(r"\bgemini[\s-]*(\d+(?:\.\d+)?)[\s-]*(flash[\s-]*lite|flash|pro)\b", re.IGNORECASE)
# SKUs that are not plain text-token prices for interactive calls.
_SKIP_RE = re.compile(
    r"\b(image|images|audio|video|grounding|search|batch|tuning|tuned|storage|hour|priority|flex|"
    r"live|embedding|provisioned|throughput|character|characters)\b",
    re.IGNORECASE,
)
_CACHED_RE = re.compile(r"\b(cached|cache|caching)\b", re.IGNORECASE)
_LONG_RE = re.compile(r"(long[\s-]*context|long\b|>\s*200\s*k|over\s*200\s*k|200k\+)", re.IGNORECASE)
_INPUT_RE = re.compile(r"\binput\b", re.IGNORECASE)
_OUTPUT_RE = re.compile(r"\b(output|thinking)\b", re.IGNORECASE)
_TOKEN_UNITS = {"count", "token", "tokens", "1"}

HttpGet = Callable[[str, Mapping[str, str]], Mapping[str, Any]]


class CatalogError(RuntimeError):
    """The catalog could not be read or held no usable Gemini prices."""


# --------------------------------------------------------------------------- HTTP


def _default_http_get(url: str, headers: Mapping[str, str]) -> Mapping[str, Any]:
    request = urllib.request.Request(url, headers=dict(headers))
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed https host
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:300]
        raise CatalogError(f"Catalog API HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise CatalogError(f"Catalog API unreachable: {exc}") from exc


def _auth(api_key: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """(extra query params, headers): an API key, else Application Default Credentials."""
    if api_key:
        return {"key": api_key}, {}
    try:
        import google.auth
        import google.auth.transport.requests

        credentials, _ = google.auth.default(scopes=[_BILLING_SCOPE])
        credentials.refresh(google.auth.transport.requests.Request())
        return {}, {"Authorization": f"Bearer {credentials.token}"}
    except Exception as exc:  # no ADC on this machine
        raise CatalogError(
            "No PRICING_CATALOG_API_KEY and no Google Application Default Credentials; "
            f"cannot read the Cloud Billing Catalog ({type(exc).__name__})"
        ) from exc


def _paged(http_get: HttpGet, url: str, params: dict[str, str], headers: dict[str, str], key: str) -> Iterable[dict]:
    token = ""
    for _ in range(_MAX_PAGES):
        query = dict(params, pageSize=str(_PAGE_SIZE))
        if token:
            query["pageToken"] = token
        page = http_get(f"{url}?{urllib.parse.urlencode(query)}", headers)
        yield from page.get(key) or []
        token = page.get("nextPageToken") or ""
        if not token:
            return
    raise CatalogError(f"Catalog paging did not finish after {_MAX_PAGES} pages")


# --------------------------------------------------------------------------- SKU parsing


@dataclass(frozen=True)
class SkuPrice:
    model: str
    kind: str  # "input" | "cached" | "output"
    long_context: bool
    per_million: float
    description: str


def _money(unit_price: Mapping[str, Any] | None) -> float:
    unit_price = unit_price or {}
    return float(unit_price.get("units") or 0) + float(unit_price.get("nanos") or 0) / 1e9


def _per_million_tokens(sku: Mapping[str, Any]) -> float | None:
    """USD per 1M tokens from the SKU's latest pricing expression, or None if not token-priced."""
    infos = sku.get("pricingInfo") or []
    if not infos:
        return None
    expression = infos[-1].get("pricingExpression") or {}
    base_unit = str(expression.get("baseUnit") or "").strip().lower()
    if base_unit not in _TOKEN_UNITS:
        return None
    factor = float(expression.get("baseUnitConversionFactor") or 1) or 1.0
    rates = expression.get("tieredRates") or []
    if not rates:
        return None
    # Tiers are usage volume steps (often a free first tier). The steady-state
    # rate is the tier with the highest start amount.
    rate = max(rates, key=lambda r: float(r.get("startUsageAmount") or 0))
    price_per_usage_unit = _money(rate.get("unitPrice"))
    return price_per_usage_unit / factor * 1_000_000


def parse_sku(sku: Mapping[str, Any]) -> SkuPrice | None:
    description = str(sku.get("description") or "")
    match = _MODEL_RE.search(description)
    if not match or _SKIP_RE.search(description):
        return None
    version, family = match.group(1), re.sub(r"[\s-]+", "-", match.group(2).lower())
    model = f"gemini-{version}-{family}"
    if _CACHED_RE.search(description):
        kind = "cached"
    elif _OUTPUT_RE.search(description):
        kind = "output"
    elif _INPUT_RE.search(description):
        kind = "input"
    else:
        return None
    per_million = _per_million_tokens(sku)
    if per_million is None or per_million <= 0:
        return None
    return SkuPrice(model, kind, bool(_LONG_RE.search(description)), per_million, description)


def build_model_prices(skus: Iterable[SkuPrice]) -> dict[str, ModelPrice]:
    """Combine SKU prices into one ``ModelPrice`` per model. First SKU seen per slot wins."""
    slots: dict[str, dict[tuple[str, bool], SkuPrice]] = {}
    for sku in skus:
        per_model = slots.setdefault(sku.model, {})
        slot = (sku.kind, sku.long_context)
        if slot in per_model:
            if abs(per_model[slot].per_million - sku.per_million) > 1e-9:
                logger.debug(
                    "Pricing: ignoring duplicate SKU %r (%.4f) for %s %s; kept %r (%.4f)",
                    sku.description, sku.per_million, sku.model, slot,
                    per_model[slot].description, per_model[slot].per_million,
                )
            continue
        per_model[slot] = sku
    prices: dict[str, ModelPrice] = {}
    for model, per_model in slots.items():
        base_in = per_model.get(("input", False))
        base_out = per_model.get(("output", False))
        if base_in is None or base_out is None:
            logger.warning("Pricing: catalog has no complete input/output price for %s; left unpriced", model)
            continue
        cached = per_model.get(("cached", False))
        if cached is None:
            logger.warning("Pricing: no cached-input SKU for %s; cached tokens use the input rate", model)
        long_in = per_model.get(("input", True))
        long_out = per_model.get(("output", True))
        long_cached = per_model.get(("cached", True))
        prices[model] = ModelPrice(
            input_uncached=base_in.per_million,
            input_cached=(cached or base_in).per_million,
            output=base_out.per_million,
            long_input_uncached=long_in.per_million if long_in else None,
            long_input_cached=long_cached.per_million if long_cached else None,
            long_output=long_out.per_million if long_out else None,
        )
    return prices


def fetch_catalog_prices(
    *,
    api_key: str | None,
    service_names: Iterable[str],
    http_get: HttpGet = _default_http_get,
    base_url: str = CATALOG_BASE_URL,
) -> tuple[dict[str, ModelPrice], str]:
    """Read the catalog and return (prices, source description). Raises CatalogError."""
    params, headers = _auth(api_key)
    wanted = [name.strip().lower() for name in service_names if name and name.strip()]
    services = {
        str(s.get("displayName") or "").strip().lower(): s
        for s in _paged(http_get, f"{base_url}/services", params, headers, "services")
    }
    chosen = [(name, services[name]) for name in wanted if name in services]
    if not chosen:
        raise CatalogError(f"None of the billing services {wanted} were found in the catalog")
    skus: list[SkuPrice] = []
    for _, service in chosen:  # configured order = priority when SKUs overlap
        url = f"{base_url}/{service['name']}/skus"
        for raw in _paged(http_get, url, dict(params, currencyCode="USD"), headers, "skus"):
            parsed = parse_sku(raw)
            if parsed is not None:
                skus.append(parsed)
    prices = build_model_prices(skus)
    if not prices:
        raise CatalogError("Catalog returned no usable Gemini text-token prices")
    source = "Cloud Billing Catalog: " + ", ".join(s.get("displayName") or n for n, s in chosen)
    return prices, source


# --------------------------------------------------------------------------- refresher


class PriceRefresher:
    """Daemon thread: load prices now, refresh daily, back off on failure."""

    def __init__(
        self,
        *,
        fetch: Callable[[], tuple[dict[str, ModelPrice], str]],
        refresh_seconds: float = 24 * 3600,
        initial_retry_seconds: float = 60,
        max_retry_seconds: float = 3600,
        on_success: Callable[[], None] | None = None,
        on_prices: Callable[[dict[str, ModelPrice], str], None] | None = None,
    ) -> None:
        self._fetch = fetch
        self._refresh_seconds = refresh_seconds
        self._initial_retry = initial_retry_seconds
        self._max_retry = max_retry_seconds
        self._on_success = on_success
        self._on_prices = on_prices or (lambda prices, source: install_prices(prices, source=source))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="pricing-refresher", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def refresh_once(self) -> bool:
        """One fetch attempt. Keeps existing prices on failure. Returns success."""
        try:
            prices, source = self._fetch()
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            logger.warning("Pricing: refresh failed, keeping previous prices: %s", message)
            note_refresh_attempt(error=message, next_refresh_at=None)
            return False
        try:
            self._on_prices(prices, source)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            logger.exception("Pricing: could not store catalog prices")
            note_refresh_attempt(error=message, next_refresh_at=None)
            return False
        note_refresh_attempt(error=None, next_refresh_at=None, catalog_ok=True)
        if self._on_success is not None:
            try:
                self._on_success()
            except Exception:
                logger.exception("Pricing: post-refresh repricing failed")
        return True

    def _run(self) -> None:
        retry = self._initial_retry
        while not self._stop.is_set():
            if self.refresh_once():
                retry = self._initial_retry
                wait = self._refresh_seconds
            else:
                wait = retry
                retry = min(retry * 2, self._max_retry)
            next_at = (datetime.now(UTC) + timedelta(seconds=wait)).isoformat()
            note_refresh_attempt(error=None, next_refresh_at=next_at)
            self._stop.wait(wait)


_refresher: PriceRefresher | None = None
_refresher_lock = threading.Lock()


def start_default_refresher() -> PriceRefresher | None:
    """Start the process-wide refresher from settings. Idempotent; never raises."""
    global _refresher
    with _refresher_lock:
        if _refresher is not None:
            return _refresher
        try:
            from ..config import settings
            from .price_registry import default_sync, record_catalog_prices

            if not settings.pricing_catalog_enabled:
                logger.info("Pricing: catalog refresh disabled (PRICING_CATALOG_ENABLED=0); using seed/manual prices")
                return None

            def fetch() -> tuple[dict[str, ModelPrice], str]:
                return fetch_catalog_prices(
                    api_key=settings.pricing_catalog_api_key or None,
                    service_names=settings.pricing_catalog_services,
                )

            def store(prices: dict[str, ModelPrice], source: str) -> None:
                prices = {m: replace(p, provider=p.provider or "google") for m, p in prices.items()}
                if settings.pricing_registry_enabled:
                    record_catalog_prices(settings.chat_history_db, prices)
                    sync = default_sync()
                    if sync is not None:
                        sync.sync_once(force=True)
                else:
                    install_prices(prices, source=source)

            _refresher = PriceRefresher(
                fetch=fetch,
                refresh_seconds=settings.pricing_refresh_hours * 3600,
                on_prices=store,
            )
            _refresher.start()
        except Exception:
            logger.exception("Pricing: refresher could not start; costs stay unpriced")
            return None
        return _refresher


def stop_default_refresher() -> None:
    if _refresher is not None:
        _refresher.stop()
