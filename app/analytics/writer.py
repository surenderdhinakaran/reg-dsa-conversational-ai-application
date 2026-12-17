"""Background writer: journals every telemetry record, then copies it into SQLite.

Write path (a chat turn never waits on SQLite and never fails because of it):

1. When a pipeline step ends, its row is appended to this process's journal
   and flushed to disk. When the turn ends, the whole turn is appended the same
   way, then queued in memory.
2. One daemon thread per process copies queued turns into SQLite. Writes are
   idempotent upserts, so writing the same turn twice is harmless.
3. If a write fails or the queue is full, the turn is still in the journal and
   is replayed once the writer is idle. Journals of dead processes are replayed
   by any live one (see ``journal.py``).
4. When nothing is pending, the journal is rotated once it passes a size limit.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

from .journal import TelemetryJournal, recover_orphaned_journals, turns_from_records
from .schema import ensure_analytics_schema
from .store import purge_older_than, write_turn

logger = logging.getLogger(__name__)

PURGE_INTERVAL_SECONDS = 24 * 3600
STUCK_TURN_SECONDS = 3600
MAX_RETRY_DELAY_SECONDS = 30.0


class AnalyticsWriter:
    """Journals every record, then writes it to SQLite on one daemon thread.

    ``journal_step`` and ``submit`` never block on SQLite and never raise.
    """

    def __init__(
        self,
        db_path: str,
        max_queue: int = 1000,
        *,
        journal_dir: str | None = None,
        retention_days: int = 0,
        rotate_bytes: int = 1_000_000,
        recovery_interval_seconds: float = 60.0,
        idle_poll_seconds: float = 1.0,
    ) -> None:
        self.db_path = db_path
        self._queue: queue.Queue[tuple[dict[str, Any], list[dict[str, Any]]]] = queue.Queue(maxsize=max_queue)
        self._schema_ready = False
        self._retention_days = retention_days
        self._rotate_bytes = rotate_bytes
        self._recovery_interval = recovery_interval_seconds
        self._idle_poll = idle_poll_seconds
        self._needs_rescan = threading.Event()
        self._stop = threading.Event()
        self._in_flight: dict[str, float] = {}
        self._in_flight_lock = threading.Lock()
        self._last_recovery = 0.0
        self._last_purge = 0.0
        self._retry_delay = 0.0
        self.stats = {"written": 0, "write_failures": 0, "journal_failures": 0, "queue_full": 0, "recovered": 0}
        self.journal: TelemetryJournal | None = None
        if journal_dir:
            try:
                self.journal = TelemetryJournal(journal_dir)
            except Exception:
                logger.exception("Analytics journal unavailable in %s; falling back to memory-only queue", journal_dir)
        self._thread = threading.Thread(target=self._run, name="analytics-writer", daemon=True)
        self._thread.start()

    # -- producer side (chat threads) --------------------------------------

    def begin_turn(self, turn_id: str) -> None:
        with self._in_flight_lock:
            self._in_flight[turn_id] = time.monotonic()

    def journal_step(self, turn_meta: dict[str, Any], step_row: dict[str, Any]) -> None:
        if self.journal is None:
            return
        try:
            if not self.journal.append({"kind": "step", "turn_meta": turn_meta, "step": step_row}):
                self.stats["journal_failures"] += 1
        except Exception:
            self.stats["journal_failures"] += 1
            logger.exception("Analytics journal_step failed")

    def submit(self, turn: dict[str, Any], steps: list[dict[str, Any]]) -> bool:
        journaled = False
        try:
            if self.journal is not None:
                journaled = self.journal.append({"kind": "turn", "turn": turn, "steps": steps})
                if not journaled:
                    self.stats["journal_failures"] += 1
        except Exception:
            logger.exception("Analytics journal append failed")
        finally:
            with self._in_flight_lock:
                self._in_flight.pop(turn.get("turn_id"), None)
        try:
            self._queue.put_nowait((turn, steps))
            return True
        except queue.Full:
            self.stats["queue_full"] += 1
            if journaled:
                self._needs_rescan.set()
                logger.warning("Analytics queue full; turn_id=%s kept in journal for replay", turn.get("turn_id"))
                return True
            logger.error("Analytics queue full and journal unavailable; dropped turn_id=%s", turn.get("turn_id"))
            return False
        except Exception:
            logger.exception("Analytics submit failed")
            return False

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until queued records are written. Returns False on timeout."""
        done = threading.Event()

        def _wait() -> None:
            self._queue.join()
            done.set()

        threading.Thread(target=_wait, daemon=True).start()
        return done.wait(timeout)

    def close(self, timeout: float = 5.0) -> None:
        """Write what is queued, then release the journal (deleted only if nothing is pending)."""
        flushed = self.flush(timeout)
        self._stop.set()
        if self.journal is not None:
            with self._in_flight_lock:
                idle = not self._in_flight
            clean = flushed and idle and not self._needs_rescan.is_set()
            self.journal.close(delete=clean)
            if not clean:
                logger.warning("Analytics: journal %s kept for replay by another process", self.journal.journal_id)

    def status(self) -> dict[str, Any]:
        return {
            "journal": str(self.journal.path) if self.journal else None,
            "queued": self._queue.qsize(),
            "pending_replay": self._needs_rescan.is_set(),
            **self.stats,
        }

    # -- writer thread -----------------------------------------------------

    def _ensure_schema(self) -> None:
        if not self._schema_ready:
            ensure_analytics_schema(self.db_path)
            self._schema_ready = True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                turn, steps = self._queue.get(timeout=self._idle_poll)
            except queue.Empty:
                self._idle_tasks()
                continue
            try:
                if self._retry_delay:
                    time.sleep(self._retry_delay)
                self._ensure_schema()
                write_turn(self.db_path, turn, steps)
                self.stats["written"] += 1
                self._retry_delay = 0.0
            except Exception:
                self.stats["write_failures"] += 1
                self._retry_delay = min(MAX_RETRY_DELAY_SECONDS, (self._retry_delay or 0.5) * 2)
                if self.journal is not None:
                    self._needs_rescan.set()
                logger.exception(
                    "Analytics write failed for turn_id=%s (%s); retry from journal in %.1fs",
                    turn.get("turn_id"),
                    "kept in journal" if self.journal is not None else "lost",
                    self._retry_delay,
                )
            finally:
                self._queue.task_done()

    def _idle_tasks(self) -> None:
        now = time.monotonic()
        try:
            if self._needs_rescan.is_set() and self.journal is not None and self._queue.empty():
                self._replay_own_journal()
            if self.journal is not None and now - self._last_recovery >= self._recovery_interval:
                self._last_recovery = now
                self._ensure_schema()
                self.stats["recovered"] += recover_orphaned_journals(
                    self.db_path, str(self.journal.directory), own_id=self.journal.journal_id
                )
            if self._retention_days > 0 and now - self._last_purge >= PURGE_INTERVAL_SECONDS:
                self._last_purge = now
                self._ensure_schema()
                deleted = purge_older_than(self.db_path, self._retention_days)
                if deleted:
                    logger.info(
                        "Analytics retention: deleted %d turns older than %d days", deleted, self._retention_days
                    )
            self._maybe_rotate()
        except Exception:
            logger.exception("Analytics idle maintenance failed; will retry")

    def _replay_own_journal(self) -> None:
        assert self.journal is not None
        with self._in_flight_lock:
            running = set(self._in_flight)
        self._ensure_schema()
        turns = turns_from_records(self.journal.read(), include_incomplete=False, skip=running)
        for turn, steps, _ in turns:
            write_turn(self.db_path, turn, steps)
        self._needs_rescan.clear()
        self._retry_delay = 0.0
        if turns:
            logger.info("Analytics: replayed %d turns from own journal", len(turns))

    def _maybe_rotate(self) -> None:
        if self.journal is None or self.journal.size() < self._rotate_bytes:
            return
        if not self._queue.empty() or self._needs_rescan.is_set():
            return
        with self._in_flight_lock:
            # Ignore turns stuck for over an hour (a tracker that never finished).
            cutoff = time.monotonic() - STUCK_TURN_SECONDS
            for turn_id in [t for t, started in self._in_flight.items() if started < cutoff]:
                self._in_flight.pop(turn_id, None)
            if self._in_flight:
                return
            self.journal.rotate()


_default_writer: AnalyticsWriter | None = None
_default_writer_lock = threading.Lock()


def default_journal_dir(db_path: str, configured: str | None) -> str:
    if configured:
        return configured
    return str(Path(db_path).resolve().parent / "analytics_journal")


def get_default_writer() -> AnalyticsWriter | None:
    """Process-wide writer for CHAT_HISTORY_DB, or None if it cannot be created."""
    global _default_writer
    if _default_writer is not None:
        return _default_writer
    with _default_writer_lock:
        if _default_writer is None:
            try:
                from ..config import settings

                _default_writer = AnalyticsWriter(
                    settings.chat_history_db,
                    journal_dir=default_journal_dir(settings.chat_history_db, settings.analytics_journal_dir),
                    retention_days=settings.analytics_retention_days,
                )
            except Exception:
                logger.exception("Analytics writer unavailable; telemetry disabled")
                return None
    return _default_writer


def close_default_writer(timeout: float = 5.0) -> None:
    global _default_writer
    with _default_writer_lock:
        writer, _default_writer = _default_writer, None
    if writer is not None:
        writer.close(timeout)
