"""Persistent, versioned model price registry (``llm_model_prices``, ``llm_model_aliases``).

Why a table rather than prices fetched into memory only:
- A price that is not reachable at runtime (no Billing API access on the VM,
  a model Google's catalog does not describe, OpenAI / Bedrock models) used to
  leave every call unpriced at $0. The table always has an answer: seed
  defaults, catalog prices and prices added by an admin.
- Every price version is kept (insert-only), so the dashboard can show which
  rate priced which call, and a new price never rewrites past costs.
- All workers read the same table, so a price added through the API reaches
  every worker within ``PRICING_RELOAD_SECONDS`` without a restart (``sync.py``).

Sources, lowest to highest precedence: ``seed`` (bundled JSON file),
``catalog`` (Google Cloud Billing Catalog, when reachable), ``manual`` (API).
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..db import connect, utc_now_iso, write_transaction
from ..providers import infer_provider
from .book import (
    BILLING_UNITS,
    DEFAULT_LONG_CONTEXT_THRESHOLD,
    SOURCE_CATALOG,
    SOURCE_MANUAL,
    SOURCE_SEED,
    UNIT_TOKEN,
    ModelPrice,
    install_price_versions,
    normalize_model_name,
    to_utc_iso,
)

logger = logging.getLogger(__name__)

DEFAULT_SEED_FILE = Path(__file__).with_name("default_model_prices.json")

PRICE_COLUMNS = (
    "price_id",
    "model",
    "provider",
    "source",
    "effective_from",
    "currency",
    "input_per_million",
    "cached_input_per_million",
    "output_per_million",
    "cache_write_per_million",
    "long_context_threshold",
    "long_input_per_million",
    "long_cached_input_per_million",
    "long_output_per_million",
    "note",
    "created_by",
    "created_at",
    "effective_to",
    "storage_per_million_hour",
    "billing_unit",
)

# Columns added after the first release; ALTERed into existing tables.
_ADDED_PRICE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("effective_to", "TEXT"),
    ("storage_per_million_hour", "REAL"),
    ("billing_unit", "TEXT NOT NULL DEFAULT 'token'"),
)

REGISTRY_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS llm_model_prices (
        price_id INTEGER PRIMARY KEY AUTOINCREMENT,
        model TEXT NOT NULL,
        provider TEXT,
        source TEXT NOT NULL,
        effective_from TEXT NOT NULL,
        currency TEXT NOT NULL DEFAULT 'USD',
        input_per_million REAL NOT NULL CHECK (input_per_million >= 0),
        cached_input_per_million REAL NOT NULL CHECK (cached_input_per_million >= 0),
        output_per_million REAL NOT NULL CHECK (output_per_million >= 0),
        cache_write_per_million REAL,
        long_context_threshold INTEGER,
        long_input_per_million REAL,
        long_cached_input_per_million REAL,
        long_output_per_million REAL,
        note TEXT,
        created_by TEXT,
        created_at TEXT NOT NULL,
        effective_to TEXT,
        storage_per_million_hour REAL,
        billing_unit TEXT NOT NULL DEFAULT 'token',
        UNIQUE (model, provider, source, effective_from)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_model_prices_model ON llm_model_prices(model, effective_from)",
    """
    CREATE TABLE IF NOT EXISTS llm_model_aliases (
        alias TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        note TEXT,
        created_by TEXT,
        created_at TEXT NOT NULL
    )
    """,
    # Catalog prices that moved more than PRICING_CATALOG_HOLD_CHANGE (or broke a sanity
    # rule) and were not applied. One row per model and provider, the latest proposal.
    """
    CREATE TABLE IF NOT EXISTS llm_model_price_holds (
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        reason TEXT NOT NULL,
        proposed_json TEXT NOT NULL,
        first_seen_at TEXT NOT NULL,
        last_seen_at TEXT NOT NULL,
        PRIMARY KEY (model, provider)
    )
    """,
    # Small key/value state shared by all workers (e.g. when the catalog was last read).
    """
    CREATE TABLE IF NOT EXISTS llm_pricing_state (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TEXT NOT NULL
    )
    """,
)


class PriceValidationError(ValueError):
    """A price or alias that cannot be stored."""


def create_registry_tables(conn: sqlite3.Connection) -> None:
    for statement in REGISTRY_SCHEMA:
        conn.execute(statement)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(llm_model_prices)")}
    for column, ddl in _ADDED_PRICE_COLUMNS:  # fixed names, never user input
        if column not in existing:
            conn.execute(f"ALTER TABLE llm_model_prices ADD COLUMN {column} {ddl}")


# --------------------------------------------------------------------------- rows <-> prices


@dataclass(frozen=True)
class PriceInput:
    """A price to store. Rates are USD per 1M tokens."""

    model: str
    input_per_million: float
    cached_input_per_million: float | None
    output_per_million: float
    provider: str | None = None
    effective_from: str | None = None
    cache_write_per_million: float | None = None
    long_context_threshold: int | None = None
    long_input_per_million: float | None = None
    long_cached_input_per_million: float | None = None
    long_output_per_million: float | None = None
    currency: str = "USD"
    note: str | None = None
    effective_to: str | None = None
    storage_per_million_hour: float | None = None
    billing_unit: str = UNIT_TOKEN


def _validate(price: PriceInput) -> PriceInput:
    model = normalize_model_name(price.model)
    if not model:
        raise PriceValidationError("model is required")
    rates = {
        "input_per_million": price.input_per_million,
        "cached_input_per_million": price.cached_input_per_million,
        "output_per_million": price.output_per_million,
        "cache_write_per_million": price.cache_write_per_million,
        "long_input_per_million": price.long_input_per_million,
        "long_cached_input_per_million": price.long_cached_input_per_million,
        "long_output_per_million": price.long_output_per_million,
        "storage_per_million_hour": price.storage_per_million_hour,
    }
    for name, value in rates.items():
        if value is not None and (value < 0 or math.isnan(value)):
            raise PriceValidationError(f"{name} must be a non-negative number")
    if price.long_output_per_million is not None and price.long_input_per_million is None:
        raise PriceValidationError("long_input_per_million is required when long-context rates are given")
    if (price.currency or "USD").upper() != "USD":
        raise PriceValidationError("only USD prices are supported")
    try:
        effective = to_utc_iso(price.effective_from) or utc_now_iso()
    except ValueError as exc:
        raise PriceValidationError(f"effective_from is not an ISO date/time: {price.effective_from}") from exc
    try:
        ends = to_utc_iso(price.effective_to)
    except ValueError as exc:
        raise PriceValidationError(f"effective_to is not an ISO date/time: {price.effective_to}") from exc
    if ends is not None and ends <= effective:
        raise PriceValidationError("effective_to must be later than effective_from")
    unit = (price.billing_unit or UNIT_TOKEN).strip().lower()
    if unit not in BILLING_UNITS:
        raise PriceValidationError(f"billing_unit must be one of {', '.join(BILLING_UNITS)}")
    return PriceInput(
        model=model,
        provider=(price.provider or infer_provider(model)).strip().lower(),
        input_per_million=float(price.input_per_million),
        cached_input_per_million=float(
            price.cached_input_per_million if price.cached_input_per_million is not None else price.input_per_million
        ),
        output_per_million=float(price.output_per_million),
        effective_from=effective,
        cache_write_per_million=price.cache_write_per_million,
        long_context_threshold=(
            price.long_context_threshold or DEFAULT_LONG_CONTEXT_THRESHOLD
            if price.long_input_per_million is not None
            else None
        ),
        long_input_per_million=price.long_input_per_million,
        long_cached_input_per_million=price.long_cached_input_per_million,
        long_output_per_million=price.long_output_per_million,
        currency="USD",
        note=price.note,
        effective_to=ends,
        storage_per_million_hour=price.storage_per_million_hour,
        billing_unit=unit,
    )


def _row_to_price(row: Mapping[str, Any]) -> ModelPrice:
    return ModelPrice(
        input_uncached=row["input_per_million"],
        input_cached=row["cached_input_per_million"],
        output=row["output_per_million"],
        long_input_uncached=row["long_input_per_million"],
        long_input_cached=row["long_cached_input_per_million"],
        long_output=row["long_output_per_million"],
        long_context_threshold=row["long_context_threshold"] or DEFAULT_LONG_CONTEXT_THRESHOLD,
        cache_write=row["cache_write_per_million"],
        provider=row["provider"],
        source=row["source"],
        effective_from=row["effective_from"],
        price_id=row["price_id"],
        currency=row["currency"] or "USD",
        effective_to=row["effective_to"],
        storage_per_million_hour=row["storage_per_million_hour"],
        billing_unit=row["billing_unit"] or UNIT_TOKEN,
    )


def _insert(
    conn: sqlite3.Connection, price: PriceInput, *, source: str, created_by: str | None, ignore: bool
) -> int | None:
    verb = "INSERT OR IGNORE" if ignore else "INSERT"
    cursor = conn.execute(
        f"{verb} INTO llm_model_prices (model, provider, source, effective_from, currency, input_per_million, "
        "cached_input_per_million, output_per_million, cache_write_per_million, long_context_threshold, "
        "long_input_per_million, long_cached_input_per_million, long_output_per_million, note, created_by, created_at, "
        "effective_to, storage_per_million_hour, billing_unit) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            price.model,
            price.provider,
            source,
            price.effective_from,
            price.currency,
            price.input_per_million,
            price.cached_input_per_million,
            price.output_per_million,
            price.cache_write_per_million,
            price.long_context_threshold,
            price.long_input_per_million,
            price.long_cached_input_per_million,
            price.long_output_per_million,
            price.note,
            created_by,
            utc_now_iso(),
            price.effective_to,
            price.storage_per_million_hour,
            price.billing_unit,
        ),
    )
    return cursor.lastrowid if cursor.rowcount else None


# --------------------------------------------------------------------------- seed


def _seed_entry(entry: Mapping[str, Any], default_effective: str | None) -> PriceInput:
    return PriceInput(
        model=str(entry["model"]),
        provider=entry.get("provider"),
        input_per_million=float(entry["input"]),
        cached_input_per_million=entry.get("cached_input"),
        output_per_million=float(entry["output"]),
        effective_from=entry.get("effective_from") or default_effective,
        cache_write_per_million=entry.get("cache_write"),
        long_context_threshold=entry.get("long_context_threshold"),
        long_input_per_million=entry.get("long_input"),
        long_cached_input_per_million=entry.get("long_cached_input"),
        long_output_per_million=entry.get("long_output"),
        note=entry.get("note"),
        effective_to=entry.get("effective_to"),
        storage_per_million_hour=entry.get("storage_per_hour"),
        billing_unit=entry.get("billing_unit") or UNIT_TOKEN,
    )


def _fill_seed_columns(conn: sqlite3.Connection, price: PriceInput) -> int:
    """Give an existing seed row the columns added later (storage rate, unit, end).

    Seed rows are insert-only by key, so without this a database seeded before
    a column existed would never get, e.g., the context-cache storage rate.
    Only empty values are filled; rates already stored are never changed.
    """
    cursor = conn.execute(
        "UPDATE llm_model_prices SET "
        "storage_per_million_hour = COALESCE(storage_per_million_hour, ?), "
        "effective_to = COALESCE(effective_to, ?), "
        "billing_unit = CASE WHEN ? != 'token' AND billing_unit = 'token' THEN ? ELSE billing_unit END "
        "WHERE model = ? AND provider = ? AND source = ? AND effective_from = ? AND ("
        "(storage_per_million_hour IS NULL AND ? IS NOT NULL) OR (effective_to IS NULL AND ? IS NOT NULL) "
        "OR (? != 'token' AND billing_unit = 'token'))",
        (
            price.storage_per_million_hour,
            price.effective_to,
            price.billing_unit,
            price.billing_unit,
            price.model,
            price.provider,
            SOURCE_SEED,
            price.effective_from,
            price.storage_per_million_hour,
            price.effective_to,
            price.billing_unit,
        ),
    )
    return cursor.rowcount


# Dated seed prices inserted by this process whose effective_from is already past
# (e.g. a price change shipped in a new release). Calls made since then were costed
# at the older rate, so the startup sync re-costs them (see take_backdated_seed_prices).
_backdated_seed_prices: list[dict[str, str]] = []


def take_backdated_seed_prices() -> list[dict[str, str]]:
    """Return and clear the backdated seed prices added by apply_seed in this process."""
    taken = list(_backdated_seed_prices)
    _backdated_seed_prices.clear()
    return taken


def apply_seed(conn: sqlite3.Connection, seed_file: str | Path | None) -> int:
    """Insert seed prices and aliases that are not stored yet. Returns rows added."""
    if not seed_file:
        return 0
    path = Path(seed_file)
    if not path.is_file():
        logger.warning("Pricing: seed file %s not found; skipping seed prices", path)
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    default_effective = data.get("effective_from")
    added = 0
    for entry in data.get("models") or []:
        try:
            price = _validate(_seed_entry(entry, default_effective))
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Pricing: skipping invalid seed entry %r: %s", entry, exc)
            continue
        if _insert(conn, price, source=SOURCE_SEED, created_by="seed", ignore=True):
            added += 1
            effective = to_utc_iso(price.effective_from)
            if entry.get("effective_from") and effective and effective <= utc_now_iso():
                _backdated_seed_prices.append(
                    {"model": normalize_model_name(price.model), "provider": price.provider or infer_provider(price.model), "effective_from": effective}
                )
        else:
            added += _fill_seed_columns(conn, price)
    for alias, model in (data.get("aliases") or {}).items():
        cursor = conn.execute(
            "INSERT OR IGNORE INTO llm_model_aliases (alias, model, note, created_by, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (normalize_model_name(alias), normalize_model_name(model), "seed", "seed", utc_now_iso()),
        )
        added += cursor.rowcount
    if added:
        logger.info("Pricing: added %d seed prices/aliases from %s", added, path)
    return added


# --------------------------------------------------------------------------- writes


def add_price(
    db_path: str, price: PriceInput, *, source: str = SOURCE_MANUAL, created_by: str | None = None
) -> dict[str, Any]:
    """Store a new price version and return it. Raises PriceValidationError."""
    clean = _validate(price)
    with closing(connect(db_path, rows=True)) as conn:
        try:
            price_id = _insert(conn, clean, source=source, created_by=created_by, ignore=False)
        except sqlite3.IntegrityError as exc:
            raise PriceValidationError(
                f"a {source} {clean.provider} price for {clean.model} effective {clean.effective_from} already exists"
            ) from exc
        return dict(conn.execute("SELECT * FROM llm_model_prices WHERE price_id = ?", (price_id,)).fetchone())


def set_alias(
    db_path: str, alias: str, model: str, *, created_by: str | None = None, note: str | None = None
) -> dict[str, Any]:
    alias_n, model_n = normalize_model_name(alias), normalize_model_name(model)
    if not alias_n or not model_n:
        raise PriceValidationError("alias and model are required")
    if alias_n == model_n:
        raise PriceValidationError("an alias cannot point to itself")
    with closing(connect(db_path, rows=True)) as conn:
        conn.execute(
            "INSERT INTO llm_model_aliases (alias, model, note, created_by, created_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(alias) DO UPDATE SET model = excluded.model, note = excluded.note, "
            "created_by = excluded.created_by, created_at = excluded.created_at",
            (alias_n, model_n, note, created_by, utc_now_iso()),
        )
        return dict(conn.execute("SELECT * FROM llm_model_aliases WHERE alias = ?", (alias_n,)).fetchone())


def delete_alias(db_path: str, alias: str) -> bool:
    with closing(connect(db_path)) as conn:
        return (
            conn.execute("DELETE FROM llm_model_aliases WHERE alias = ?", (normalize_model_name(alias),)).rowcount > 0
        )


_RATE_EPSILON = 1e-12


def _insane(candidate: PriceInput) -> str | None:
    """Why ``candidate`` cannot be a real token price (cached <= input <= output), or None."""
    cached, inp, out = (
        candidate.cached_input_per_million,
        candidate.input_per_million,
        candidate.output_per_million,
    )
    if cached is not None and cached > inp + _RATE_EPSILON:
        return f"cached input {cached} is above input {inp} per 1M"
    if inp > out + _RATE_EPSILON:
        return f"input {inp} is above output {out} per 1M"
    return None


def _implausible(
    reference: Mapping[str, Any], candidate: PriceInput, max_change: float, hold_change: float = 0.0
) -> str | None:
    """Why ``candidate`` should not be applied automatically compared with ``reference``, or None.

    ``max_change``: a ratio beyond this is a misread SKU. ``hold_change``: a relative
    move beyond this (0.25 = 25%) waits for a person to confirm it.
    """
    for label, col in (
        ("input", "input_per_million"),
        ("cached input", "cached_input_per_million"),
        ("output", "output_per_million"),
    ):
        old, new = reference[col], getattr(candidate, col)
        if not old or not new:
            continue
        if max_change > 0 and not (1 / max_change <= new / old <= max_change):
            return f"{label} {old} -> {new} per 1M is more than {max_change:g}x"
        if hold_change > 0 and abs(new - old) / old > hold_change + _RATE_EPSILON:
            return f"{label} {old} -> {new} per 1M moved more than {hold_change:.0%}"
    return None


def get_state(db_path: str, key: str) -> str | None:
    try:
        with closing(connect(db_path)) as conn:
            row = conn.execute("SELECT value FROM llm_pricing_state WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError:
        return None
    return row[0] if row else None


def set_state(db_path: str, key: str, value: str | None) -> None:
    if value is None:
        return
    with write_transaction(db_path) as conn:
        conn.execute(
            "INSERT INTO llm_pricing_state (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, value, utc_now_iso()),
        )


def record_catalog_prices(
    db_path: str,
    prices: Mapping[str, ModelPrice] | Iterable[tuple[str, ModelPrice]],
    *,
    max_change: float = 5.0,
    hold_change: float = 0.0,
) -> int:
    """``record_catalog_price_changes``, returning only the number of prices stored."""
    return len(record_catalog_price_changes(db_path, prices, max_change=max_change, hold_change=hold_change))


# A catalog effective time older than this is not trusted to backdate a price.
_MAX_BACKDATE_DAYS = 32


def record_catalog_price_changes(
    db_path: str,
    prices: Mapping[str, ModelPrice] | Iterable[tuple[str, ModelPrice]],
    *,
    max_change: float = 5.0,
    hold_change: float = 0.0,
) -> list[dict[str, Any]]:
    """Store catalog prices that differ from the latest catalog price of the same model and provider.

    Each change becomes a new version, effective from when Google changed it (the
    price's ``effective_from`` from a timeline read) or else now. Calls made before
    it keep the price they were billed at. Several workers may run this at once: the
    check and the insert share one write transaction, so a change is stored once.
    Returns one ``{model, provider, effective_from, backdated}`` per stored change.

    A price is held (not stored, kept in ``llm_model_price_holds`` and shown on
    /pricing/status) when it breaks cached <= input <= output, when it is more than
    ``max_change`` times above or below the price stored for that model and provider
    (catalog, else seed/manual), or when it moved more than ``hold_change`` (a
    fraction). A SKU Google reworded can parse to a wrong number, and a wrong price
    would silently skew every cost, so a big move waits for a person: they confirm
    it by adding it with POST /pricing/models. Returns the number of prices stored.
    """
    items = list(prices.items()) if isinstance(prices, Mapping) else list(prices)
    with write_transaction(db_path, rows=True) as conn:
        now = utc_now_iso()
        changes = [_store_catalog_price(conn, model, price, now, max_change, hold_change) for model, price in items]
    return [c for c in changes if c is not None]


def _effective_from(p: ModelPrice, latest: Mapping[str, Any] | None, now: str) -> str:
    """When a catalog change took effect: Google's effective time when it is usable, else now."""
    try:
        when = to_utc_iso(p.effective_from)
    except ValueError:
        return now
    if when is None or when > now:
        return now
    oldest = (datetime.fromisoformat(now) - timedelta(days=_MAX_BACKDATE_DAYS)).isoformat()
    if when < oldest or (latest is not None and when <= latest["effective_from"]):
        return now
    return when


def _checked_storage(
    conn: sqlite3.Connection, name: str, provider: str, storage: float | None, max_change: float
) -> float | None:
    """The catalog's cache-storage rate when it agrees with the stored one, else None (stored rate stays).

    The catalog's unit for storage is not documented, so a value is trusted only
    when it is within ``max_change`` (at least 5x) of a rate already stored.
    """
    if storage is None:
        return None
    row = conn.execute(
        "SELECT storage_per_million_hour FROM llm_model_prices WHERE model = ? AND provider = ? "
        "AND storage_per_million_hour IS NOT NULL ORDER BY effective_from DESC LIMIT 1",
        (name, provider),
    ).fetchone()
    limit = max(max_change, 5.0)
    if row is None or not row[0] or not (1 / limit <= storage / row[0] <= limit):
        logger.info(
            "Pricing: catalog cache-storage rate %s for %s %s not used (stored rate %s)",
            storage,
            provider,
            name,
            row[0] if row else None,
        )
        return None
    return storage


def _hold(conn: sqlite3.Connection, candidate: PriceInput, reason: str, now: str) -> None:
    proposed = {
        "input_per_million": candidate.input_per_million,
        "cached_input_per_million": candidate.cached_input_per_million,
        "output_per_million": candidate.output_per_million,
        "long_input_per_million": candidate.long_input_per_million,
        "long_cached_input_per_million": candidate.long_cached_input_per_million,
        "long_output_per_million": candidate.long_output_per_million,
    }
    conn.execute(
        "INSERT INTO llm_model_price_holds (model, provider, reason, proposed_json, first_seen_at, last_seen_at) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(model, provider) DO UPDATE SET reason = excluded.reason, "
        "first_seen_at = CASE WHEN proposed_json = excluded.proposed_json THEN first_seen_at "
        "ELSE excluded.first_seen_at END, proposed_json = excluded.proposed_json, last_seen_at = excluded.last_seen_at",
        (candidate.model, candidate.provider, reason, json.dumps(proposed, sort_keys=True), now, now),
    )


def _release_hold(conn: sqlite3.Connection, model: str, provider: str) -> None:
    conn.execute("DELETE FROM llm_model_price_holds WHERE model = ? AND provider = ?", (model, provider))


def _store_catalog_price(
    conn: sqlite3.Connection, model: str, p: ModelPrice, now: str, max_change: float, hold_change: float = 0.0
) -> dict[str, Any] | None:
    name = normalize_model_name(model)
    provider = (p.provider or infer_provider(name)).strip().lower()
    latest = conn.execute(
        "SELECT * FROM llm_model_prices WHERE model = ? AND provider = ? AND source = ? "
        "ORDER BY effective_from DESC LIMIT 1",
        (name, provider, SOURCE_CATALOG),
    ).fetchone()
    effective = _effective_from(p, latest, now)
    candidate = PriceInput(
        model=name,
        provider=provider,
        input_per_million=p.input_uncached,
        cached_input_per_million=p.input_cached,
        output_per_million=p.output,
        effective_from=effective,
        cache_write_per_million=p.cache_write,
        long_context_threshold=p.long_context_threshold if p.long_input_uncached is not None else None,
        long_input_per_million=p.long_input_uncached,
        long_cached_input_per_million=p.long_input_cached,
        long_output_per_million=p.long_output,
        note="Cloud Billing Catalog",
        storage_per_million_hour=_checked_storage(conn, name, provider, p.storage_per_million_hour, max_change),
        billing_unit=p.billing_unit,
    )
    if latest is not None and _same_rates(latest, candidate):
        _release_hold(conn, name, provider)
        return None
    reference = (
        latest
        or conn.execute(
            "SELECT * FROM llm_model_prices WHERE model = ? AND provider = ? AND effective_from <= ? "
            "ORDER BY effective_from DESC LIMIT 1",
            (name, provider, now),
        ).fetchone()
    )
    problem = _insane(candidate) or (
        _implausible(reference, candidate, max_change, hold_change) if reference is not None else None
    )
    if problem:
        _hold(conn, candidate, problem, now)
        logger.error(
            "Pricing: held catalog price for %s %s (%s); not applied. Check Google's pricing page and "
            "add it with POST /analytics/pricing/models if it is real",
            provider,
            name,
            problem,
        )
        return None
    _release_hold(conn, name, provider)
    if not _insert(conn, _validate(candidate), source=SOURCE_CATALOG, created_by="catalog", ignore=True):
        return None
    if latest is None:
        logger.info(
            "Pricing: official %s price for %s stored: input %s, cached %s, output %s per 1M",
            provider,
            name,
            candidate.input_per_million,
            candidate.cached_input_per_million,
            candidate.output_per_million,
        )
    else:
        logger.warning(
            "Pricing: Google changed the %s price of %s: input %s -> %s, cached %s -> %s, "
            "output %s -> %s per 1M (effective %s)",
            provider,
            name,
            latest["input_per_million"],
            candidate.input_per_million,
            latest["cached_input_per_million"],
            candidate.cached_input_per_million,
            latest["output_per_million"],
            candidate.output_per_million,
            effective,
        )
    return {"model": name, "provider": provider, "effective_from": effective, "backdated": effective < now}


def _same_rates(row: Mapping[str, Any], p: PriceInput) -> bool:
    def eq(a: float | None, b: float | None) -> bool:
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)

    if (row["billing_unit"] or UNIT_TOKEN) != (p.billing_unit or UNIT_TOKEN):
        return False
    return all(
        eq(row[col], getattr(p, col))
        for col in (
            "input_per_million",
            "cached_input_per_million",
            "output_per_million",
            "cache_write_per_million",
            "long_input_per_million",
            "long_cached_input_per_million",
            "long_output_per_million",
            "storage_per_million_hour",
        )
    )


# --------------------------------------------------------------------------- reads


def _dicts(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return [dict(r) for r in cursor.execute(sql, params)]


def list_prices(conn: sqlite3.Connection, *, model: str | None = None) -> list[dict[str, Any]]:
    """Every stored price version (optionally of one model), newest first."""
    order = " ORDER BY model, effective_from DESC, price_id DESC"
    if model:
        return _dicts(conn, "SELECT * FROM llm_model_prices WHERE model = ?" + order, (normalize_model_name(model),))
    return _dicts(conn, "SELECT * FROM llm_model_prices" + order)


def list_aliases(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return _dicts(conn, "SELECT * FROM llm_model_aliases ORDER BY alias")


def held_catalog_prices(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Catalog prices waiting for a person to confirm them, newest first."""
    try:
        rows = _dicts(conn, "SELECT * FROM llm_model_price_holds ORDER BY last_seen_at DESC")
    except sqlite3.OperationalError:
        return []
    for row in rows:
        row["proposed"] = json.loads(row.pop("proposed_json") or "{}")
    return rows


def manual_prices_behind_catalog(conn: sqlite3.Connection, now: str | None = None) -> list[dict[str, Any]]:
    """Open-ended manual prices that a newer, different catalog price exists for.

    A manual price always wins, so when Google changes its list price after an
    admin entered one, the dashboard keeps the old manual rate. These are
    reported (and logged on reload) so the admin can end the manual price with
    ``effective_to`` or confirm it is a contract rate.
    """
    now = now or utc_now_iso()
    try:
        rows = _dicts(
            conn,
            "SELECT m.model, m.provider, m.price_id AS manual_price_id, m.effective_from AS manual_from, "
            "m.input_per_million AS manual_input, m.output_per_million AS manual_output, "
            "c.price_id AS catalog_price_id, c.effective_from AS catalog_from, "
            "c.input_per_million AS catalog_input, c.output_per_million AS catalog_output "
            "FROM llm_model_prices m JOIN llm_model_prices c "
            "ON c.model = m.model AND c.provider = m.provider AND c.source = ? "
            "AND c.effective_from > m.effective_from AND c.effective_from <= ? "
            "AND (c.effective_to IS NULL OR c.effective_to > ?) "
            "WHERE m.source = ? AND m.effective_from <= ? AND (m.effective_to IS NULL OR m.effective_to > ?) "
            "AND (abs(c.input_per_million - m.input_per_million) > 1e-12 "
            "  OR abs(c.output_per_million - m.output_per_million) > 1e-12) "
            "AND c.effective_from = (SELECT MAX(effective_from) FROM llm_model_prices x "
            "  WHERE x.model = m.model AND x.provider = m.provider AND x.source = ? AND x.effective_from <= ?) "
            "ORDER BY m.model, m.provider",
            (SOURCE_CATALOG, now, now, SOURCE_MANUAL, now, now, SOURCE_CATALOG, now),
        )
    except sqlite3.OperationalError:
        return []
    return rows


def last_catalog_change(conn: sqlite3.Connection) -> str | None:
    """When a catalog price was last stored (a Google price change or first read)."""
    row = conn.execute("SELECT MAX(created_at) FROM llm_model_prices WHERE source = ?", (SOURCE_CATALOG,)).fetchone()
    return row[0] if row else None


def registry_fingerprint(conn: sqlite3.Connection) -> tuple[Any, ...]:
    prices = conn.execute("SELECT COUNT(*), COALESCE(MAX(price_id), 0) FROM llm_model_prices").fetchone()
    aliases = conn.execute("SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM llm_model_aliases").fetchone()
    return (*tuple(prices), *tuple(aliases))


def load_price_book(db_path: str) -> tuple[Any, ...] | None:
    """Load every price version and alias into the in-memory book. Returns the fingerprint."""
    try:
        with closing(connect(db_path, rows=True)) as conn:
            fingerprint = registry_fingerprint(conn)
            rows = conn.execute("SELECT * FROM llm_model_prices").fetchall()
            aliases = {r["alias"]: r["model"] for r in conn.execute("SELECT alias, model FROM llm_model_aliases")}
            behind = manual_prices_behind_catalog(conn)
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    install_price_versions(((r["model"], _row_to_price(r)) for r in rows), aliases=aliases, source="price registry")
    for row in behind:
        logger.warning(
            "Pricing: manual price %s for %s %s (input %s, output %s per 1M) still overrides a newer catalog "
            "price (input %s, output %s, effective %s). Add effective_to to the manual price if it should end.",
            row["manual_price_id"],
            row["provider"],
            row["model"],
            row["manual_input"],
            row["manual_output"],
            row["catalog_input"],
            row["catalog_output"],
            row["catalog_from"],
        )
    return fingerprint
