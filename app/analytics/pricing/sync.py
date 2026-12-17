"""Keep every worker's in-memory price book in step with the ``llm_model_prices`` table.

Each worker runs one ``RegistrySync`` thread. Reloading is cheap (one
fingerprint query when nothing changed). After a reload, calls stored as
unpriced whose model can now be priced are repriced.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import closing
from typing import Any

from ..db import connect
from .registry import load_price_book, registry_fingerprint
from .repricing import reprice_unpriced_calls, unpriced_models_now_resolvable

logger = logging.getLogger(__name__)


class RegistrySync:
    """Daemon thread: reload the price book when the table changes, then reprice."""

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
                reloaded = self._reload(force)
                self._reprice_pending()
            except Exception:
                logger.exception("Pricing: registry sync failed; keeping the prices already loaded")
            return reloaded

    def _reload(self, force: bool) -> bool:
        with closing(connect(self._db_path)) as conn:
            fingerprint = registry_fingerprint(conn)
        if not force and fingerprint == self._fingerprint:
            return False
        self._fingerprint = load_price_book(self._db_path)
        return True

    def _reprice_pending(self) -> None:
        if self._reprice is None:
            return
        with closing(connect(self._db_path)) as conn:
            pending = unpriced_models_now_resolvable(conn)
        if pending:
            self._reprice(self._db_path)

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
            from ...config import settings

            if not settings.pricing_registry_enabled:
                logger.info("Pricing: registry disabled (PRICING_REGISTRY_ENABLED=0)")
                return None
            _sync = RegistrySync(
                settings.chat_history_db,
                interval_seconds=settings.pricing_reload_seconds,
                reprice=reprice_unpriced_calls,
            )
            _sync.sync_once(force=True)
            _recost_backdated_seed_prices(settings.chat_history_db)
            _recost_zero_cost_calls(settings.chat_history_db)
            _sync.start()
        except Exception:
            logger.exception("Pricing: registry sync could not start")
            return None
        return _sync


def _recost_backdated_seed_prices(db_path: str) -> None:
    """Re-cost calls made after a newly shipped seed price took effect. Never raises."""
    try:
        from .catalog import _billed_names_since
        from .registry import take_backdated_seed_prices
        from .repricing import reprice_calls

        for change in take_backdated_seed_prices():
            recosted = sum(
                reprice_calls(db_path, model=billed, start=change["effective_from"], force=True)["calls"]
                for billed in _billed_names_since(db_path, change)
            )
            if recosted:
                logger.warning(
                    "Pricing: new seed price for %s %s from %s; re-costed %d calls made since then",
                    change["provider"],
                    change["model"],
                    change["effective_from"],
                    recosted,
                )
    except Exception:
        logger.exception("Pricing: re-costing calls for new seed prices failed")


def _recost_zero_cost_calls(db_path: str) -> None:
    """Price calls an older version stored as $0 despite having tokens. Never raises."""
    try:
        from .repricing import reprice_zero_cost_calls

        recosted = reprice_zero_cost_calls(db_path)
        if recosted:
            logger.warning("Pricing: re-costed %d calls stored at $0 although they had tokens", recosted)
    except Exception:
        logger.exception("Pricing: re-costing $0 calls failed")


def default_sync() -> RegistrySync | None:
    return _sync


def stop_default_sync() -> None:
    if _sync is not None:
        _sync.stop()
