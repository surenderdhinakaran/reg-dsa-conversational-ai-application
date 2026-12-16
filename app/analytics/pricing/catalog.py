"""Automatic price updates: Google's official list prices from the Cloud Billing Catalog API.

The catalog (``cloudbilling.googleapis.com``) is the price list Google bills from,
per billing service. "Vertex AI" prices are stored as provider ``google_vertex``,
"Gemini API" prices as provider ``google``; the same model name has different
prices on the two.

How it works:
- ``fetch_catalog_prices`` finds the configured services (``PRICING_CATALOG_SERVICES``,
  default "Vertex AI"), pages through their SKUs and turns the Gemini text-token SKUs
  ("Gemini 2.5 Pro Text Input - Predictions", "... Text Input (Long) - Predictions",
  output and cached-input SKUs) into one ``ModelPrice`` per model.
- It also reads the context-cache storage SKUs ("... Caching Storage ...", USD per
  1M token-hours) and the "Embeddings for Text" SKU (USD per 1M characters, for
  text-embedding-004/005 and text-multilingual-embedding-002). Their units are not
  documented, so such a value is used only when it is within
  ``PRICING_CATALOG_MAX_CHANGE`` of the stored (seed) rate; otherwise the stored
  rate stays in use.
- ``PriceRefresher`` runs it on a daemon thread: shortly after startup, then every
  ``PRICING_REFRESH_HOURS``. Only prices that changed are stored, as new dated
  ``catalog`` versions (``registry.record_catalog_price_changes``); every worker then
  reloads the price book and calls that had no price are repriced.
- Each read asks for the price timeline since the previous successful read
  (``startTime``). A price Google changed in between is stored effective from the
  moment Google changed it (the SKU's ``effectiveTime``), and the calls made since
  then are re-costed at the new price.
- A failed fetch keeps the prices already in use. Missing credentials are logged once
  and retried only at the normal interval, not in a tight loop.

Nothing here runs on a chat request. SKU matching reads SKU descriptions; a model whose
SKUs stop matching keeps its last stored price (seed, catalog or manual).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .book import UNIT_CHARACTER, ModelPrice, install_prices, note_refresh_attempt, to_utc_iso
from .registry import get_state, record_catalog_price_changes, set_state
from .sync import default_sync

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
    r"live|embedding|provisioned|throughput|character|characters|"
    # discounted / special-purpose variants of the same model (Vertex AI lists them side by side)
    r"deferred|off[\s-]*peak|codemender|cyber)\b",
    re.IGNORECASE,
)
_CACHED_RE = re.compile(r"\b(cached|cache|caching)\b", re.IGNORECASE)
_LONG_RE = re.compile(r"(long[\s-]*context|long\b|>\s*200\s*k|over\s*200\s*k|200k\+)", re.IGNORECASE)
_INPUT_RE = re.compile(r"\binput\b", re.IGNORECASE)
_OUTPUT_RE = re.compile(r"\b(output|thinking)\b", re.IGNORECASE)
_TOKEN_UNITS = {"count", "token", "tokens", "1"}
_GA_RE = re.compile(r"\bGA\b")
_THINKING_RE = re.compile(r"\bthinking\b", re.IGNORECASE)
_REGIONAL_RE = re.compile(r"\bregional\b", re.IGNORECASE)

# Context-cache storage SKUs ("Gemini 2.5 Pro Input Text Caching Storage - Predictions").
_STORAGE_RE = re.compile(r"\b(cach\w*)\b.*\bstorage\b|\bstorage\b.*\bcach\w*\b", re.IGNORECASE)
_STORAGE_SKIP_RE = re.compile(r"\b(image|images|audio|video|batch|tuning|tuned|provisioned)\b", re.IGNORECASE)
# "Embeddings for Text - Predictions": the text embedding models billed per character.
_EMBEDDING_RE = re.compile(r"^\s*embeddings?\s+for\s+text\b", re.IGNORECASE)
_EMBEDDING_SKIP_RE = re.compile(r"\b(batch|tuning|tuned|multimodal|image|video|gemini)\b", re.IGNORECASE)
TEXT_EMBEDDING_MODELS = ("text-embedding-005", "text-embedding-004", "text-multilingual-embedding-002")
_EMBEDDING_KEY = "text-embeddings"
STATE_LAST_READ = "catalog_last_read_at"
# True when the chat models are called on a regional Vertex endpoint (VERTEX_LOCATION
# set to a region, no express-mode API key): Gemini 3+ costs 1.1x there, so the
# "Regional" SKU is the price that applies. False = global endpoint price.
_prefer_regional = False


def set_regional_endpoint(regional: bool) -> None:
    global _prefer_regional
    _prefer_regional = bool(regional)


def uses_regional_endpoint(location: str | None, api_key: str | None) -> bool:
    """Whether calls go to a regional endpoint (priced by the "Regional" SKUs)."""
    loc = (location or "").strip().lower()
    return bool(loc) and loc != "global" and not (api_key or "").strip()
_LA = "America/Los_Angeles"

HttpGet = Callable[[str, Mapping[str, str]], Mapping[str, Any]]
# [(model, price)] from fetch_catalog_prices; a {model: price} mapping is accepted too.
CatalogPrices = Iterable[tuple[str, ModelPrice]] | Mapping[str, ModelPrice]


def _pairs(prices: CatalogPrices) -> list[tuple[str, ModelPrice]]:
    return list(prices.items()) if isinstance(prices, Mapping) else list(prices)


class CatalogError(RuntimeError):
    """The catalog could not be read or held no usable Gemini prices."""

    # True when retrying soon cannot help (no credentials, API disabled, key refused).
    permanent: bool = False


class CatalogAccessError(CatalogError):
    permanent = True


VERTEX_SERVICE_ID = "C7E2-9256-1C43"  # Cloud Billing service id of Vertex AI
_VERTEX_NAME_RE = re.compile(r"vertex ai|gemini enterprise agent platform", re.IGNORECASE)


def provider_for_service(service: Mapping[str, Any]) -> str:
    """google_vertex for the Vertex AI billing service, google for the Gemini API."""
    name = str(service.get("displayName") or "")
    if service.get("serviceId") == VERTEX_SERVICE_ID or _VERTEX_NAME_RE.fullmatch(name.strip()):
        return "google_vertex"
    return "google"


# --------------------------------------------------------------------------- HTTP


def _default_http_get(url: str, headers: Mapping[str, str]) -> Mapping[str, Any]:
    request = urllib.request.Request(url, headers=dict(headers))
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 - fixed https host
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = " ".join(exc.read().decode("utf-8", "replace").split())[:300]
        error = CatalogAccessError if exc.code in (400, 401, 403) else CatalogError
        hint = ""
        if "API keys are not supported" in body:
            hint = (
                " (this key type is refused: AI Studio / Vertex express keys starting with 'AQ.' do not work; "
                "create a standard API key under Google Cloud console > APIs & Services > Credentials)"
            )
        elif "API key not valid" in body:
            hint = " (the key is wrong, deleted, or from a project without the Cloud Billing API enabled)"
        elif "has not been used" in body or "is disabled" in body:
            hint = " (enable the Cloud Billing API in the key's project)"
        raise error(f"Catalog API HTTP {exc.code}{hint}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise CatalogError(f"Catalog API unreachable: {exc}") from exc


def _auth(api_key: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """(extra query params, headers): an API key, else Application Default Credentials.

    The key goes in a header, not the URL, so it never appears in proxy or access logs.
    """
    if api_key:
        return {}, {"X-Goog-Api-Key": api_key}
    try:
        import google.auth
        import google.auth.transport.requests

        credentials, _ = google.auth.default(scopes=[_BILLING_SCOPE])
        credentials.refresh(google.auth.transport.requests.Request())
        return {}, {"Authorization": f"Bearer {credentials.token}"}
    except Exception as exc:  # no ADC on this machine
        raise CatalogAccessError(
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
    kind: str  # "input" | "cached" | "output" | "storage" (per 1M token-hours) | "embedding" (per 1M chars)
    long_context: bool
    per_million: float
    description: str
    effective_time: str | None = None  # when the SKU's latest price took effect (with a startTime read)

    @property
    def preference(self) -> int:
        """Which SKU wins when two describe the same price slot with different prices.

        Vertex AI still lists pre-GA SKUs next to the current ones, e.g.
        "Gemini 2.5 Flash Text Input - Predictions" ($0.15, preview) and
        "Gemini 2.5 Flash GA Text Input - Predictions" ($0.30, billed today):
        the GA SKU wins. Global-endpoint SKUs win over "Regional" ones, unless the app
        calls a regional endpoint (``set_regional_endpoint``). For output,
        the thinking rate wins, since 2.5 models think by default (on GA SKUs the two
        rates are the same).
        """
        score = 4 if _GA_RE.search(self.description) else 0
        # The global endpoint price (what express-mode API keys use), or the regional
        # endpoints' price (1.1x for Gemini 3+) when the app calls a regional endpoint.
        if _REGIONAL_RE.search(self.description):
            score += 2 if _prefer_regional else -2
        if self.kind == "output" and _THINKING_RE.search(self.description):
            score += 1
        return score


def _money(unit_price: Mapping[str, Any] | None) -> float:
    unit_price = unit_price or {}
    return float(unit_price.get("units") or 0) + float(unit_price.get("nanos") or 0) / 1e9


def _effective_time(sku: Mapping[str, Any]) -> str | None:
    infos = sku.get("pricingInfo") or []
    try:
        return to_utc_iso(infos[-1].get("effectiveTime")) if infos else None
    except (TypeError, ValueError):
        return None


def _per_million_tokens(sku: Mapping[str, Any], *, any_unit: bool = False) -> float | None:
    """USD per 1M base units from the SKU's latest pricing expression.

    None when the SKU is not token-priced, unless ``any_unit`` (storage and
    embedding SKUs, whose base units are checked against the stored rate instead).
    """
    infos = sku.get("pricingInfo") or []
    if not infos:
        return None
    expression = infos[-1].get("pricingExpression") or {}
    base_unit = str(expression.get("baseUnit") or "").strip().lower()
    if base_unit not in _TOKEN_UNITS and not any_unit:
        return None
    factor = float(expression.get("baseUnitConversionFactor") or 1) or 1.0
    rates = expression.get("tieredRates") or []
    if not rates:
        return None
    # Tiers are usage volume steps (often a free first tier). The steady-state
    # rate is the tier with the highest start amount.
    rate = max(rates, key=lambda r: float(r.get("startUsageAmount") or 0))
    price_per_usage_unit = _money(rate.get("unitPrice"))
    # Rounded so float noise (0.049999999999999996) is not stored or seen as a price change.
    return round(price_per_usage_unit / factor * 1_000_000, 9)


def _parse_unit_sku(sku: Mapping[str, Any], description: str) -> SkuPrice | None:
    """A context-cache storage or text-embedding SKU, or None."""
    match = _MODEL_RE.search(description)
    if match and _STORAGE_RE.search(description) and not _STORAGE_SKIP_RE.search(description):
        family = re.sub(r"[\s-]+", "-", match.group(2).lower())
        model = f"gemini-{match.group(1)}-{family}"
        kind = "storage"
    elif _EMBEDDING_RE.search(description) and not _EMBEDDING_SKIP_RE.search(description):
        model, kind = _EMBEDDING_KEY, "embedding"
    else:
        return None
    per_million = _per_million_tokens(sku, any_unit=True)
    if per_million is None or per_million <= 0:
        return None
    return SkuPrice(model, kind, False, per_million, description, _effective_time(sku))


def parse_sku(sku: Mapping[str, Any]) -> SkuPrice | None:
    description = str(sku.get("description") or "")
    unit_sku = _parse_unit_sku(sku, description)
    if unit_sku is not None:
        return unit_sku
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
    return SkuPrice(model, kind, bool(_LONG_RE.search(description)), per_million, description, _effective_time(sku))


def build_model_prices(skus: Iterable[SkuPrice]) -> dict[str, ModelPrice]:
    """Combine SKU prices into one ``ModelPrice`` per model.

    Per price slot the most specific current SKU wins (see ``SkuPrice.preference``);
    among equals, the first seen.
    """
    slots: dict[str, dict[tuple[str, bool], SkuPrice]] = {}
    for sku in skus:
        per_model = slots.setdefault(sku.model, {})
        slot = (sku.kind, sku.long_context)
        kept = per_model.get(slot)
        if kept is not None and sku.preference <= kept.preference:
            if abs(kept.per_million - sku.per_million) > 1e-9:
                logger.debug(
                    "Pricing: ignoring SKU %r (%.4f) for %s %s; kept %r (%.4f)",
                    sku.description,
                    sku.per_million,
                    sku.model,
                    slot,
                    kept.description,
                    kept.per_million,
                )
            continue
        per_model[slot] = sku
    prices: dict[str, ModelPrice] = {}
    embedding = slots.pop(_EMBEDDING_KEY, {}).get(("embedding", False))
    if embedding is not None:
        rate = embedding.per_million
        for name in TEXT_EMBEDDING_MODELS:
            prices[name] = ModelPrice(
                rate, rate, rate, billing_unit=UNIT_CHARACTER, effective_from=embedding.effective_time
            )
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
        storage = per_model.get(("storage", False))
        times = [sku.effective_time for sku in per_model.values() if sku.effective_time]
        prices[model] = ModelPrice(
            input_uncached=base_in.per_million,
            input_cached=(cached or base_in).per_million,
            output=base_out.per_million,
            long_input_uncached=long_in.per_million if long_in else None,
            long_input_cached=long_cached.per_million if long_cached else None,
            long_output=long_out.per_million if long_out else None,
            storage_per_million_hour=storage.per_million if storage else None,
            effective_from=max(times) if times else None,
        )
    return prices


def _wanted(service: Mapping[str, Any], wanted: list[str]) -> int | None:
    """Position of ``service`` in the configured list (by display name or id), else None."""
    name = str(service.get("displayName") or "").strip().lower()
    service_id = str(service.get("serviceId") or "").strip().lower()
    for index, entry in enumerate(wanted):
        if entry in (name, service_id, f"services/{service_id}"):
            return index
        if entry == "vertex ai" and service_id == VERTEX_SERVICE_ID.lower():
            return index  # Vertex AI under a new display name (e.g. Gemini Enterprise Agent Platform)
    return None


def catalog_start_time(last_read: str | None, now: datetime | None = None) -> str | None:
    """``startTime`` for a timeline read since ``last_read``.

    The API wants the range inside one calendar month in America/Los_Angeles, so a
    read from an earlier month starts at this month's first instant instead.
    """
    if not last_read:
        return None
    from zoneinfo import ZoneInfo

    now = now or datetime.now(UTC)
    try:
        start = datetime.fromisoformat(str(last_read))
    except ValueError:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    month_start = now.astimezone(ZoneInfo(_LA)).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    start = max(start, month_start.astimezone(UTC))
    if start >= now:
        return None
    return start.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_catalog_prices(
    *,
    api_key: str | None,
    service_names: Iterable[str],
    http_get: HttpGet = _default_http_get,
    base_url: str = CATALOG_BASE_URL,
    start_time: str | None = None,
) -> tuple[list[tuple[str, ModelPrice]], str]:
    """Read the catalog: ([(model, price with provider set)], source description). Raises CatalogError.

    With ``start_time`` the SKUs carry their price timeline since then, so each
    price is dated from when Google changed it. If the API refuses the time range,
    the read is repeated for the latest prices only (dated now).
    """
    if start_time:
        try:
            return _fetch(api_key, service_names, http_get, base_url, start_time)
        except CatalogError as exc:
            logger.warning("Pricing: catalog timeline read failed (%s); reading latest prices only", exc)
    return _fetch(api_key, service_names, http_get, base_url, None)


def _fetch(
    api_key: str | None,
    service_names: Iterable[str],
    http_get: HttpGet,
    base_url: str,
    start_time: str | None,
) -> tuple[list[tuple[str, ModelPrice]], str]:
    params, headers = _auth(api_key)
    wanted = [name.strip().lower() for name in service_names if name and name.strip()]
    services = list(_paged(http_get, f"{base_url}/services", params, headers, "services"))
    chosen = sorted(((pos, s) for s in services if (pos := _wanted(s, wanted)) is not None), key=lambda item: item[0])
    if not chosen:
        nearby = sorted(
            str(s.get("displayName"))
            for s in services
            if re.search(r"vertex|gemini|agent platform", str(s.get("displayName") or ""), re.IGNORECASE)
        )
        raise CatalogError(f"None of the billing services {wanted} were found; similar services: {nearby}")
    result: list[tuple[str, ModelPrice]] = []
    for _, service in chosen:
        provider = provider_for_service(service)
        skus: list[SkuPrice] = []
        url = f"{base_url}/{service['name']}/skus"
        sku_params = dict(params, currencyCode="USD", **({"startTime": start_time} if start_time else {}))
        for raw in _paged(http_get, url, sku_params, headers, "skus"):
            parsed = parse_sku(raw)
            if parsed is not None:
                skus.append(parsed)
        for model, price in build_model_prices(skus).items():
            # Without a time range, effectiveTime only says "within the last 12 hours".
            dated = price.effective_from if start_time else None
            result.append((model, replace(price, provider=provider, source="catalog", effective_from=dated)))
    if not result:
        raise CatalogError("Catalog returned no usable Gemini text-token prices")
    source = "Cloud Billing Catalog: " + ", ".join(str(s.get("displayName") or s.get("name")) for _, s in chosen)
    return result, source


# --------------------------------------------------------------------------- refresher


class PriceRefresher:
    """Daemon thread: load prices now, refresh daily, back off on failure.

    With ``key_source`` it also re-reads the API key every ``tick_seconds`` (a local
    read, no network) and fetches at once when a key appears or changes, so a key
    added after deployment works within minutes, without a restart.
    """

    def __init__(
        self,
        *,
        fetch: Callable[[], tuple[CatalogPrices, str]],
        refresh_seconds: float = 24 * 3600,
        initial_retry_seconds: float = 60,
        max_retry_seconds: float = 3600,
        access_retry_seconds: float = 3600,
        tick_seconds: float = 300,
        key_source: Callable[[], str | None] | None = None,
        on_success: Callable[[], None] | None = None,
        on_prices: Callable[[CatalogPrices, str], None] | None = None,
    ) -> None:
        self._fetch = fetch
        self._access_retry = access_retry_seconds
        self._tick = tick_seconds
        self._key_source = key_source
        self._refresh_seconds = refresh_seconds
        self._initial_retry = initial_retry_seconds
        self._max_retry = max_retry_seconds
        self._on_success = on_success
        self._on_prices = on_prices or (lambda prices, source: install_prices(dict(_pairs(prices)), source=source))
        self._stop = threading.Event()
        self._access_warned = False
        # True when the last failure cannot be fixed by retrying soon (credentials / access).
        self.last_failure_permanent = False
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
            self.last_failure_permanent = bool(getattr(exc, "permanent", False))
            if self.last_failure_permanent and self._access_warned:
                logger.debug("Pricing: catalog still not accessible: %s", message)
            elif self.last_failure_permanent:
                self._access_warned = True
                logger.warning(
                    "Pricing: cannot read Google's price catalog yet, so the stored (seed/manual) prices "
                    "stay in use. A new or changed API key is picked up within %s; otherwise retrying "
                    "every %.0f h. %s",
                    f"{self._tick / 60:.0f} min" if self._tick >= 60 else f"{self._tick:.0f} s",
                    self._access_retry / 3600,
                    message,
                )
            else:
                logger.warning("Pricing: refresh failed, keeping previous prices: %s", message)
            note_refresh_attempt(error=message, next_refresh_at=None)
            return False
        self.last_failure_permanent = False
        self._access_warned = False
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

    def _key_fingerprint(self) -> str | None:
        if self._key_source is None:
            return None
        try:
            key = self._key_source()
        except Exception:
            logger.debug("Pricing: could not read the catalog API key", exc_info=True)
            return None
        return hashlib.sha256(key.encode()).hexdigest() if key else None

    def _run(self) -> None:
        retry = self._initial_retry
        next_due = 0.0  # time.monotonic() of the next fetch; 0 = now
        last_key = self._key_fingerprint()
        while not self._stop.is_set():
            key = self._key_fingerprint()
            if key != last_key:
                last_key, next_due, retry = key, 0.0, self._initial_retry
                if key:
                    logger.info("Pricing: catalog API key added or changed; reading Google's prices now")
            if time.monotonic() >= next_due:
                if self.refresh_once():
                    retry = self._initial_retry
                    wait = self._refresh_seconds
                elif self.last_failure_permanent:
                    wait = self._access_retry  # a new key is still picked up at the next tick
                else:
                    wait = retry
                    retry = min(retry * 2, self._max_retry)
                next_due = time.monotonic() + wait
                next_at = (datetime.now(UTC) + timedelta(seconds=wait)).isoformat()
                note_refresh_attempt(error=None, next_refresh_at=next_at)
            self._stop.wait(max(0.0, min(self._tick, next_due - time.monotonic())))


def _read_env_file(path: Path) -> str | None:
    """PRICING_CATALOG_API_KEY from a .env-style file, or None."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    value = None
    for raw in text.splitlines():
        line = raw.strip().removeprefix("export ").lstrip()
        if line.startswith("PRICING_CATALOG_API_KEY="):
            value = line.split("=", 1)[1].split(" #", 1)[0].strip().strip("'\"")
    return value or None


def resolve_api_key() -> str | None:
    """The Cloud Billing API key, read fresh each time (cheap, local, no network).

    Checked in order, so a key added after deployment is found without a restart:
    1. the key file ``PRICING_CATALOG_API_KEY_FILE`` (default: ``pricing_catalog_api_key``
       next to the chat history database, on the mounted data volume);
    2. the env file the app was started with (``APP_ENV_FILE``, else ``.env``), re-read;
    3. ``PRICING_CATALOG_API_KEY`` from the environment at startup.
    """
    from ...config import settings

    key_file = Path(settings.pricing_catalog_api_key_file) if settings.pricing_catalog_api_key_file else None
    if key_file is not None:
        try:
            value = key_file.read_text(encoding="utf-8").strip()
            if value:
                return value
        except OSError:
            pass
    env_file = Path(os.getenv("APP_ENV_FILE", "").strip() or ".env")
    return _read_env_file(env_file) or settings.pricing_catalog_api_key or None


def apply_catalog_prices(
    db_path: str,
    prices: Iterable[tuple[str, ModelPrice]],
    *,
    max_change: float,
    hold_change: float,
) -> list[dict[str, Any]]:
    """Store changed catalog prices, reload every worker's book and re-cost calls since each change.

    A change dated in the past (Google changed the price between two reads) re-costs
    that model's calls from the change on, so no call keeps the old price.
    """
    from .repricing import reprice_calls

    changes = record_catalog_price_changes(db_path, prices, max_change=max_change, hold_change=hold_change)
    if not changes:
        return changes
    sync = default_sync()
    if sync is not None:
        sync.sync_once(force=True)  # reload now and reprice unpriced calls
    else:
        from .registry import load_price_book

        load_price_book(db_path)
    for change in changes:
        if not change["backdated"]:
            continue
        recosted = 0
        for billed in _billed_names_since(db_path, change):
            recosted += reprice_calls(db_path, model=billed, start=change["effective_from"], force=True)["calls"]
        logger.warning(
            "Pricing: %s %s changed at %s; re-costed %d calls made since then at the new price",
            change["provider"],
            change["model"],
            change["effective_from"],
            recosted,
        )
    return changes


def _billed_names_since(db_path: str, change: Mapping[str, Any]) -> list[str]:
    """Billed model names (e.g. dated builds such as ``-001``) that price as the changed model."""
    from contextlib import closing

    from ..db import connect
    from .book import resolve_price

    with closing(connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT billed_model FROM chatbot_llm_call_analytics WHERE created_at >= ? AND provider = ?",
            (change["effective_from"], change["provider"]),
        ).fetchall()
    return [r[0] for r in rows if r[0] and resolve_price(r[0], provider=change["provider"])[0] == change["model"]]


_refresher: PriceRefresher | None = None
_refresher_lock = threading.Lock()


def start_default_refresher() -> PriceRefresher | None:
    """Start the process-wide refresher from settings. Idempotent; never raises."""
    global _refresher
    with _refresher_lock:
        if _refresher is not None:
            return _refresher
        try:
            from ...config import settings

            if not settings.pricing_catalog_enabled:
                logger.info("Pricing: automatic price updates off (PRICING_CATALOG_ENABLED=0); using stored prices")
                return None
            regional = uses_regional_endpoint(settings.vertex_location, settings.google_api_key)
            set_regional_endpoint(regional)
            logger.info(
                "Pricing: using %s endpoint prices (VERTEX_LOCATION=%s)",
                "regional" if regional else "global",
                settings.vertex_location or "-",
            )

            read_started: dict[str, str] = {}

            def fetch() -> tuple[CatalogPrices, str]:
                read_started["at"] = datetime.now(UTC).isoformat()
                last_read = (
                    get_state(settings.chat_history_db, STATE_LAST_READ) if settings.pricing_registry_enabled else None
                )
                return fetch_catalog_prices(
                    api_key=resolve_api_key(),
                    service_names=settings.pricing_catalog_services,
                    start_time=catalog_start_time(last_read),
                )

            def store(prices: CatalogPrices, source: str) -> None:
                if settings.pricing_registry_enabled:
                    apply_catalog_prices(
                        settings.chat_history_db,
                        _pairs(prices),
                        max_change=settings.pricing_catalog_max_change,
                        hold_change=settings.pricing_catalog_hold_change,
                    )
                    set_state(settings.chat_history_db, STATE_LAST_READ, read_started.get("at"))
                else:
                    install_prices(dict(_pairs(prices)), source=source)

            _refresher = PriceRefresher(
                fetch=fetch,
                refresh_seconds=max(1.0, settings.pricing_refresh_hours) * 3600,
                tick_seconds=max(10.0, settings.pricing_catalog_key_check_seconds),
                key_source=resolve_api_key,
                on_prices=store,
            )
            _refresher.start()
        except Exception:
            logger.exception("Pricing: catalog refresher could not start; stored prices stay in use")
            return None
        return _refresher


def stop_default_refresher() -> None:
    if _refresher is not None:
        _refresher.stop()
