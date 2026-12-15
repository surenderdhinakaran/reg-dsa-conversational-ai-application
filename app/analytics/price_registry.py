"""Persistent, versioned model price registry (``llm_model_prices``, ``llm_model_aliases``).

Why a table rather than prices fetched into memory only:
- A price that is not reachable at runtime (no Billing API access on the VM,
  a model Google's catalog does not describe, OpenAI / Bedrock models) used to
  leave every call unpriced at $0. The table always has an answer: seed
  defaults, catalog prices and prices added by an admin.
- Every price version is kept (insert-only), so the dashboard can show which
  rate priced which call, and a new price never rewrites past costs.
- All workers read the same table, so a price added through the API reaches
  every worker within ``PRICING_RELOAD_SECONDS`` without a restart.

Sources, lowest to highest precedence: ``seed`` (bundled JSON file),
``catalog`` (Google Cloud Billing Catalog, when reachable), ``manual`` (API).
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .pricing import (
    DEFAULT_LONG_CONTEXT_THRESHOLD,
    SOURCE_CATALOG,
    SOURCE_MANUAL,
    SOURCE_SEED,
    ModelPrice,
    install_price_versions,
    TokenUsage,
    calculate_cost,
    normalize_model_name,
    to_utc_iso,
)
from .providers import infer_provider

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
)


class PriceValidationError(ValueError):
    """A price or alias that cannot be stored."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.row_factory = sqlite3.Row
    return conn


def create_registry_tables(conn: sqlite3.Connection) -> None:
    for statement in REGISTRY_SCHEMA:
        conn.execute(statement)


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
    }
    for name, value in rates.items():
        if value is not None and (value < 0 or value != value):
            raise PriceValidationError(f"{name} must be a non-negative number")
    if price.long_output_per_million is not None and price.long_input_per_million is None:
        raise PriceValidationError("long_input_per_million is required when long-context rates are given")
    if (price.currency or "USD").upper() != "USD":
        raise PriceValidationError("only USD prices are supported")
    try:
        effective = to_utc_iso(price.effective_from) or _now_iso()
    except ValueError as exc:
        raise PriceValidationError(f"effective_from is not an ISO date/time: {price.effective_from}") from exc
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
    )


def _insert(conn: sqlite3.Connection, price: PriceInput, *, source: str, created_by: str | None, ignore: bool) -> int | None:
    verb = "INSERT OR IGNORE" if ignore else "INSERT"
    cursor = conn.execute(
        f"{verb} INTO llm_model_prices (model, provider, source, effective_from, currency, input_per_million, "
        "cached_input_per_million, output_per_million, cache_write_per_million, long_context_threshold, "
        "long_input_per_million, long_cached_input_per_million, long_output_per_million, note, created_by, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            price.model, price.provider, source, price.effective_from, price.currency,
            price.input_per_million, price.cached_input_per_million, price.output_per_million,
            price.cache_write_per_million, price.long_context_threshold, price.long_input_per_million,
            price.long_cached_input_per_million, price.long_output_per_million, price.note, created_by, _now_iso(),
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
    )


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
    for alias, model in (data.get("aliases") or {}).items():
        cursor = conn.execute(
            "INSERT OR IGNORE INTO llm_model_aliases (alias, model, note, created_by, created_at) VALUES (?, ?, ?, ?, ?)",
            (normalize_model_name(alias), normalize_model_name(model), "seed", "seed", _now_iso()),
        )
        added += cursor.rowcount
    if added:
        logger.info("Pricing: added %d seed prices/aliases from %s", added, path)
    return added


# --------------------------------------------------------------------------- writes


def add_price(db_path: str, price: PriceInput, *, source: str = SOURCE_MANUAL, created_by: str | None = None) -> dict[str, Any]:
    """Store a new price version and return it. Raises PriceValidationError."""
    clean = _validate(price)
    conn = _connect(db_path)
    try:
        try:
            price_id = _insert(conn, clean, source=source, created_by=created_by, ignore=False)
        except sqlite3.IntegrityError as exc:
            raise PriceValidationError(
                f"a {source} {clean.provider} price for {clean.model} effective {clean.effective_from} already exists"
            ) from exc
        row = conn.execute("SELECT * FROM llm_model_prices WHERE price_id = ?", (price_id,)).fetchone()
        return dict(row)
    finally:
        conn.close()


def set_alias(db_path: str, alias: str, model: str, *, created_by: str | None = None, note: str | None = None) -> dict[str, Any]:
    alias_n, model_n = normalize_model_name(alias), normalize_model_name(model)
    if not alias_n or not model_n:
        raise PriceValidationError("alias and model are required")
    if alias_n == model_n:
        raise PriceValidationError("an alias cannot point to itself")
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT INTO llm_model_aliases (alias, model, note, created_by, created_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(alias) DO UPDATE SET model = excluded.model, note = excluded.note, "
            "created_by = excluded.created_by, created_at = excluded.created_at",
            (alias_n, model_n, note, created_by, _now_iso()),
        )
        return dict(conn.execute("SELECT * FROM llm_model_aliases WHERE alias = ?", (alias_n,)).fetchone())
    finally:
        conn.close()


def delete_alias(db_path: str, alias: str) -> bool:
    conn = _connect(db_path)
    try:
        return conn.execute("DELETE FROM llm_model_aliases WHERE alias = ?", (normalize_model_name(alias),)).rowcount > 0
    finally:
        conn.close()


def _implausible(reference: Mapping[str, Any], candidate: PriceInput, max_change: float) -> str | None:
    """Why ``candidate`` looks like a misread SKU compared with ``reference``, or None."""
    if max_change <= 0:
        return None
    for label, col in (("input", "input_per_million"), ("output", "output_per_million")):
        old, new = reference[col], getattr(candidate, col)
        if old and new and not (1 / max_change <= new / old <= max_change):
            return f"{label} {old} -> {new} per 1M is more than {max_change:g}x"
    return None


def record_catalog_prices(
    db_path: str,
    prices: Mapping[str, ModelPrice] | Iterable[tuple[str, ModelPrice]],
    *,
    max_change: float = 5.0,
) -> int:
    """Store catalog prices that differ from the latest catalog price of the same model and provider.

    Each change becomes a new version effective now, so calls made before it keep the
    price they were billed at. Several workers may run this at once: the check and the
    insert share one write transaction, so a change is stored once.

    A price more than ``max_change`` times above or below the price stored for that
    model and provider (catalog, else seed/manual) is not stored: a SKU Google
    reworded can parse to a wrong number, and a wrong price would silently skew every
    cost. It is logged as an error so a person can add it by hand if it is real.
    """
    items = list(prices.items()) if isinstance(prices, Mapping) else list(prices)
    conn = _connect(db_path)
    added = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        now = _now_iso()
        for model, p in items:
            name = normalize_model_name(model)
            provider = (p.provider or infer_provider(name)).strip().lower()
            latest = conn.execute(
                "SELECT * FROM llm_model_prices WHERE model = ? AND provider = ? AND source = ? "
                "ORDER BY effective_from DESC LIMIT 1",
                (name, provider, SOURCE_CATALOG),
            ).fetchone()
            candidate = PriceInput(
                model=name,
                provider=provider,
                input_per_million=p.input_uncached,
                cached_input_per_million=p.input_cached,
                output_per_million=p.output,
                effective_from=now,
                cache_write_per_million=p.cache_write,
                long_context_threshold=p.long_context_threshold if p.long_input_uncached is not None else None,
                long_input_per_million=p.long_input_uncached,
                long_cached_input_per_million=p.long_input_cached,
                long_output_per_million=p.long_output,
                note="Cloud Billing Catalog",
            )
            if latest is not None and _same_rates(latest, candidate):
                continue
            reference = latest or conn.execute(
                "SELECT * FROM llm_model_prices WHERE model = ? AND provider = ? AND effective_from <= ? "
                "ORDER BY effective_from DESC LIMIT 1",
                (name, provider, now),
            ).fetchone()
            problem = _implausible(reference, candidate, max_change) if reference is not None else None
            if problem:
                logger.error(
                    "Pricing: ignored catalog price for %s %s (%s); check Google's pricing page and add it "
                    "with POST /analytics/pricing/models if it is real",
                    provider, name, problem,
                )
                continue
            if _insert(conn, _validate(candidate), source=SOURCE_CATALOG, created_by="catalog", ignore=True):
                added += 1
                if latest is None:
                    logger.info(
                        "Pricing: official %s price for %s stored: input %s, cached %s, output %s per 1M",
                        provider, name, candidate.input_per_million, candidate.cached_input_per_million,
                        candidate.output_per_million,
                    )
                else:
                    logger.warning(
                        "Pricing: Google changed the %s price of %s: input %s -> %s, cached %s -> %s, "
                        "output %s -> %s per 1M (effective %s)",
                        provider, name, latest["input_per_million"], candidate.input_per_million,
                        latest["cached_input_per_million"], candidate.cached_input_per_million,
                        latest["output_per_million"], candidate.output_per_million, now,
                    )
        conn.execute("COMMIT")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
    return added


def _same_rates(row: Mapping[str, Any], p: PriceInput) -> bool:
    def eq(a: float | None, b: float | None) -> bool:
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-12)

    return all(
        eq(row[col], getattr(p, col))
        for col in (
            "input_per_million", "cached_input_per_million", "output_per_million", "cache_write_per_million",
            "long_input_per_million", "long_cached_input_per_million", "long_output_per_million",
        )
    )


# --------------------------------------------------------------------------- reads


def list_prices(conn: sqlite3.Connection, *, model: str | None = None) -> list[dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    sql = "SELECT * FROM llm_model_prices"
    params: tuple[Any, ...] = ()
    if model:
        sql += " WHERE model = ?"
        params = (normalize_model_name(model),)
    return [dict(r) for r in conn.execute(sql + " ORDER BY model, effective_from DESC, price_id DESC", params)]


def list_aliases(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    return [dict(r) for r in conn.execute("SELECT * FROM llm_model_aliases ORDER BY alias")]


def registry_fingerprint(conn: sqlite3.Connection) -> tuple[Any, ...]:
    prices = conn.execute("SELECT COUNT(*), COALESCE(MAX(price_id), 0) FROM llm_model_prices").fetchone()
    aliases = conn.execute("SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM llm_model_aliases").fetchone()
    return (*tuple(prices), *tuple(aliases))


def load_price_book(db_path: str) -> tuple[Any, ...] | None:
    """Load every price version and alias into the in-memory book. Returns the fingerprint."""
    conn = _connect(db_path)
    try:
        fingerprint = registry_fingerprint(conn)
        rows = conn.execute("SELECT * FROM llm_model_prices").fetchall()
        aliases = {r["alias"]: r["model"] for r in conn.execute("SELECT alias, model FROM llm_model_aliases")}
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc):
            return None
        raise
    finally:
        conn.close()
    install_price_versions(((r["model"], _row_to_price(r)) for r in rows), aliases=aliases, source="price registry")
    return fingerprint


def unpriced_models_now_resolvable(conn: sqlite3.Connection) -> list[str]:
    """Billed models of unpriced calls that the current book can now price."""
    try:
        rows = conn.execute(
            "SELECT DISTINCT billed_model, provider FROM chatbot_llm_call_analytics WHERE priced = 0 AND status = 'success'"
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [
        r[0] for r in rows
        if r[0] and calculate_cost(r[0], TokenUsage(input_uncached=1), provider=r[1]).priced
    ]


# --------------------------------------------------------------------------- background sync


class RegistrySync:
    """Daemon thread: reload the price book when the table changes, then reprice.

    Every worker runs one. Reload is cheap (one fingerprint query when nothing
    changed); repricing runs only when an unpriced call's model became priceable.
    """

    def __init__(
        self,
        db_path: str,
        *,
        interval_seconds: float = 60,
        reprice: Callable[[str], int] | None = None,
    ) -> None:
        self._db_path = db_path
        self._interval = max(1.0, interval_seconds)
        self._reprice = reprice
        self._fingerprint: tuple[Any, ...] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def sync_once(self, *, force: bool = False) -> bool:
        """Reload if changed (or forced) and reprice what became priceable. Returns True if reloaded."""
        with self._lock:
            reloaded = False
            try:
                conn = _connect(self._db_path)
                try:
                    fingerprint = registry_fingerprint(conn)
                finally:
                    conn.close()
                if force or fingerprint != self._fingerprint:
                    self._fingerprint = load_price_book(self._db_path)
                    reloaded = True
                if self._reprice is not None:
                    conn = _connect(self._db_path)
                    try:
                        pending = unpriced_models_now_resolvable(conn)
                    finally:
                        conn.close()
                    if pending:
                        self._reprice(self._db_path)
            except Exception:
                logger.exception("Pricing: registry sync failed; keeping the prices already loaded")
            return reloaded

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="pricing-registry-sync", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sync_once()


_sync: RegistrySync | None = None
_sync_lock = threading.Lock()


def start_default_sync() -> RegistrySync | None:
    """Load prices now (synchronously, so the first chat is priced) and start the reload loop."""
    global _sync
    with _sync_lock:
        if _sync is not None:
            return _sync
        try:
            from ..config import settings
            from .repricing import reprice_unpriced_calls

            if not settings.pricing_registry_enabled:
                logger.info("Pricing: registry disabled (PRICING_REGISTRY_ENABLED=0)")
                return None
            _sync = RegistrySync(
                settings.chat_history_db,
                interval_seconds=settings.pricing_reload_seconds,
                reprice=reprice_unpriced_calls,
            )
            _sync.sync_once(force=True)
            _sync.start()
        except Exception:
            logger.exception("Pricing: registry sync could not start")
            return None
        return _sync


def default_sync() -> RegistrySync | None:
    return _sync


def stop_default_sync() -> None:
    if _sync is not None:
        _sync.stop()
