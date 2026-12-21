"""Crash-safe, per-process telemetry journal and recovery of journals left by dead processes.

Each process appends every finished step and turn to its own JSON-lines file,
fsync'd before the call returns, so a turn survives a crash before it reaches
SQLite. Ownership is shown by an OS lock on ``<id>.lock``: a journal whose lock
can be taken belongs to a process that has exited, and is replayed and deleted
by ``recover_orphaned_journals``. A turn that has steps but no final record is
saved with status ``interrupted`` so the cost of its LLM calls is not lost.

What can still be lost: a step that was running at the instant of a crash, and
everything if the disk itself is lost.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections.abc import Collection, Iterable
from contextlib import suppress
from pathlib import Path
from typing import Any

from .db import utc_now_iso
from .schema import TURN_COLUMNS
from .store import write_turn

logger = logging.getLogger(__name__)

JournalTurn = tuple[dict[str, Any], list[dict[str, Any]], bool]  # (turn, steps, complete)


def _try_lock(handle: Any) -> bool:
    """Take an exclusive, non-blocking lock on an open file. Released when the process exits."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(handle: Any) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


class TelemetryJournal:
    """Append-only, fsync'd JSON-lines file owned by one process.

    Ownership is shown by holding an OS lock on ``<id>.lock``. A journal whose
    lock can be taken by someone else belongs to a process that has exited.
    """

    SUFFIX = ".jsonl"

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._open_new()

    def _open_new(self) -> None:
        self.journal_id = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
        self.path = self.directory / f"{self.journal_id}{self.SUFFIX}"
        self.lock_path = self.directory / f"{self.journal_id}.lock"
        self._lock_handle = open(self.lock_path, "a+b")  # noqa: SIM115 - held for the process lifetime
        if self.lock_path.stat().st_size == 0:
            self._lock_handle.write(b"\0")
            self._lock_handle.flush()
        if not _try_lock(self._lock_handle):
            raise OSError(f"cannot lock new journal {self.lock_path}")
        self._handle = open(self.path, "ab")  # noqa: SIM115

    def append(self, record: dict[str, Any]) -> bool:
        line = (json.dumps(record, ensure_ascii=True, default=str) + "\n").encode("utf-8")
        with self._lock:
            try:
                self._handle.write(line)
                self._handle.flush()
                os.fsync(self._handle.fileno())
                return True
            except OSError:
                logger.exception("Analytics journal append failed (%s)", self.path)
                return False

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def read(self) -> list[dict[str, Any]]:
        with self._lock:
            return read_journal_file(self.path)

    def rotate(self) -> None:
        """Delete this journal and start an empty one. Call only when nothing is pending."""
        with self._lock:
            self._close_files(delete=True)
            self._open_new()

    def close(self, *, delete: bool) -> None:
        with self._lock:
            self._close_files(delete=delete)

    def _close_files(self, *, delete: bool) -> None:
        with suppress(OSError):
            self._handle.close()
        _unlock(self._lock_handle)
        with suppress(OSError):
            self._lock_handle.close()
        if delete:
            _delete_quietly(self.path, self.lock_path)


def read_journal_file(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        with open(path, "rb") as handle:
            for raw in handle:
                try:
                    records.append(json.loads(raw))
                except ValueError:
                    continue  # a torn final line from a crash mid-write
    except OSError:
        pass
    return records


def turns_from_records(
    records: Iterable[dict[str, Any]],
    *,
    include_incomplete: bool,
    skip: Collection[str] = (),
) -> list[JournalTurn]:
    """Group journal records into (turn, steps, complete) tuples."""
    complete: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    partial: dict[str, dict[str, Any]] = {}
    partial_steps: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        kind = record.get("kind")
        if kind == "turn" and isinstance(record.get("turn"), dict):
            turn = record["turn"]
            complete[turn["turn_id"]] = (turn, list(record.get("steps") or []))
        elif kind == "step" and isinstance(record.get("step"), dict):
            turn_id = record["step"].get("turn_id")
            if turn_id:
                partial.setdefault(turn_id, dict(record.get("turn_meta") or {}, turn_id=turn_id))
                partial_steps.setdefault(turn_id, {})[record["step"]["step_id"]] = record["step"]
    result = [(turn, steps, True) for turn_id, (turn, steps) in complete.items() if turn_id not in skip]
    if include_incomplete:
        for turn_id, meta in partial.items():
            if turn_id in complete or turn_id in skip:
                continue
            steps = sorted(partial_steps[turn_id].values(), key=lambda s: s.get("step_order") or 0)
            result.append((_interrupted_turn(meta, steps), steps, False))
    return result


def _interrupted_turn(meta: dict[str, Any], steps: list[dict[str, Any]]) -> dict[str, Any]:
    turn = {col: meta.get(col) for col in TURN_COLUMNS}
    cached = sum(int(s.get("cached_tokens") or 0) for s in steps)
    inputs = sum(int(s.get("input_tokens") or 0) for s in steps)
    thinking = sum(int(s.get("thinking_tokens") or 0) for s in steps)
    answer = sum(int(s.get("output_tokens") or 0) for s in steps)
    turn.update(
        status="interrupted",
        has_sql_repaired=int(any(s.get("step_name") == "repair_sql" for s in steps)),
        is_follow_up=0,
        total_latency_seconds=round(sum(float(s.get("latency_seconds") or 0) for s in steps), 4),
        total_tokens=inputs + thinking + answer,
        input_tokens_uncached=max(0, inputs - cached),
        input_tokens_cached=cached,
        output_tokens_thinking=thinking,
        output_tokens_answer=answer,
        total_cost_usd=sum(float(s.get("cost_usd") or 0) for s in steps),
        user_rating=None,
        created_at=meta.get("created_at") or (steps[0].get("created_at") if steps else utc_now_iso()),
    )
    return turn


def recover_orphaned_journals(db_path: str, directory: str, *, own_id: str | None = None) -> int:
    """Replay and delete journals left by processes that have exited. Returns turns written."""
    root = Path(directory)
    if not root.is_dir():
        return 0
    written = 0
    for lock_path in sorted(root.glob("*.lock")):
        journal_id = lock_path.stem
        if journal_id != own_id:
            written += _recover_locked(db_path, root, journal_id)
    # A journal whose lock file vanished (manual cleanup) is replayed too.
    for journal_path in root.glob(f"*{TelemetryJournal.SUFFIX}"):
        if journal_path.stem == own_id or (root / f"{journal_path.stem}.lock").exists():
            continue
        try:
            written += _replay(db_path, journal_path)
            _delete_quietly(journal_path)
        except Exception:
            logger.exception("Analytics: replay of unlocked journal %s failed", journal_path.name)
    return written


def _recover_locked(db_path: str, root: Path, journal_id: str) -> int:
    """Replay one journal if its owner is gone (its lock can be taken). Returns turns written."""
    lock_path = root / f"{journal_id}.lock"
    journal_path = root / f"{journal_id}{TelemetryJournal.SUFFIX}"
    try:
        handle = open(lock_path, "a+b")  # noqa: SIM115 - closed in finally
    except OSError:
        return 0
    try:
        if not _try_lock(handle):
            return 0  # owner is alive
        written = _replay(db_path, journal_path)
    except Exception:
        logger.exception("Analytics: journal recovery failed for %s; will retry", journal_id)
        return 0
    finally:
        _unlock(handle)
        handle.close()
    _delete_quietly(journal_path, lock_path)
    if written:
        logger.info("Analytics: recovered %d turns from journal %s", written, journal_id)
    return written


def _replay(db_path: str, journal_path: Path) -> int:
    turns = turns_from_records(read_journal_file(journal_path), include_incomplete=True)
    for turn, steps, is_complete in turns:
        write_turn(db_path, turn, steps, overwrite=is_complete)
    return len(turns)


def _delete_quietly(*paths: Path) -> None:
    for path in paths:
        with suppress(OSError):
            path.unlink()
