"""Background chat jobs that the browser polls for progress.

Some corporate proxies (Netskope, for one) hold a streamed response until it ends, so
the live status events from /chat/stream reach the browser all at once with the
answer. Polling sidesteps that: POST /chat/jobs starts the pipeline on a worker thread
and returns straight away, and GET /chat/jobs/{id}?since=N returns the events produced
since the client's last poll. Every request is short, so there is nothing for a proxy
to hold back.

A poll can land on a different gunicorn worker from the one running the job, so job
state lives where every worker can see it: Redis when it is reachable, otherwise a
directory on local disk. The disk store is shared by the workers of one container but
not across containers or hosts; deployments with more than one instance need Redis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid

logger = logging.getLogger(__name__)

# How often a running job proves it is alive. A job whose worker died (a gunicorn
# recycle, a crash) stops refreshing this, and polls report it as failed once it is
# older than the configured stale limit.
HEARTBEAT_SECS = 10.0

_JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")


@dataclass
class JobSnapshot:
    owner: str
    finished: bool
    updated_at: float
    events: List[Dict[str, Any]] = field(default_factory=list)


class RedisJobStore:
    def __init__(self, client: Any, ttl_seconds: int) -> None:
        self._redis = client
        self._ttl = ttl_seconds

    def _meta_key(self, job_id: str) -> str:
        return f"chat_job:{job_id}"

    def _events_key(self, job_id: str) -> str:
        return f"chat_job:{job_id}:events"

    def create(self, job_id: str, owner: str) -> None:
        pipe = self._redis.pipeline()
        pipe.hset(self._meta_key(job_id), mapping={"owner": owner, "finished": "0", "updated_at": time.time()})
        pipe.expire(self._meta_key(job_id), self._ttl)
        pipe.execute()

    def append(self, job_id: str, event: Dict[str, Any]) -> None:
        pipe = self._redis.pipeline()
        pipe.rpush(self._events_key(job_id), json.dumps(event, ensure_ascii=True, default=str))
        pipe.expire(self._events_key(job_id), self._ttl)
        pipe.hset(self._meta_key(job_id), "updated_at", time.time())
        pipe.execute()

    def touch(self, job_id: str) -> None:
        self._redis.hset(self._meta_key(job_id), "updated_at", time.time())

    def finish(self, job_id: str) -> None:
        self._redis.hset(self._meta_key(job_id), mapping={"finished": "1", "updated_at": time.time()})

    def read(self, job_id: str, since: int) -> Optional[JobSnapshot]:
        if not _JOB_ID_RE.match(job_id):
            return None
        # Meta before events: once "finished" is seen, every event is already stored.
        meta = self._redis.hgetall(self._meta_key(job_id))
        if not meta:
            return None
        raw = self._redis.lrange(self._events_key(job_id), since, -1)
        return JobSnapshot(
            owner=meta.get("owner", ""),
            finished=meta.get("finished") == "1",
            updated_at=float(meta.get("updated_at") or 0),
            events=[json.loads(item) for item in raw],
        )


class FileJobStore:
    """One directory per job: meta.json, events.jsonl (one event per line) and a done marker."""

    def __init__(self, root: str, ttl_seconds: int) -> None:
        self._root = root
        self._ttl = ttl_seconds
        os.makedirs(root, exist_ok=True)

    def _dir(self, job_id: str) -> str:
        return os.path.join(self._root, job_id)

    def _purge_expired(self) -> None:
        cutoff = time.time() - self._ttl
        for name in os.listdir(self._root):
            path = os.path.join(self._root, name)
            try:
                if os.path.getmtime(path) < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue

    def create(self, job_id: str, owner: str) -> None:
        self._purge_expired()
        os.makedirs(self._dir(job_id))
        with open(os.path.join(self._dir(job_id), "meta.json"), "w", encoding="utf-8") as fh:
            json.dump({"owner": owner}, fh)

    def append(self, job_id: str, event: Dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=True, default=str) + "\n"
        with open(os.path.join(self._dir(job_id), "events.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(line)
        self.touch(job_id)

    def touch(self, job_id: str) -> None:
        os.utime(os.path.join(self._dir(job_id), "meta.json"))

    def finish(self, job_id: str) -> None:
        open(os.path.join(self._dir(job_id), "done"), "w").close()
        self.touch(job_id)

    def read(self, job_id: str, since: int) -> Optional[JobSnapshot]:
        if not _JOB_ID_RE.match(job_id):
            return None
        job_dir = self._dir(job_id)
        meta_path = os.path.join(job_dir, "meta.json")
        try:
            with open(meta_path, encoding="utf-8") as fh:
                owner = json.load(fh).get("owner", "")
            updated_at = os.path.getmtime(meta_path)
        except (OSError, ValueError):
            return None
        # The done marker before events: once it exists, every event is already written.
        finished = os.path.exists(os.path.join(job_dir, "done"))
        try:
            with open(os.path.join(job_dir, "events.jsonl"), encoding="utf-8") as fh:
                text = fh.read()
        except FileNotFoundError:
            text = ""
        # Only whole lines: the writer may be midway through appending the last one.
        lines = text.split("\n")[:-1]
        return JobSnapshot(
            owner=owner,
            finished=finished,
            updated_at=updated_at,
            events=[json.loads(line) for line in lines[since:]],
        )


def build_store(settings: Any) -> Any:
    """CHAT_JOB_STORE picks the store: "redis", "file", or "auto" (Redis if it answers)."""
    mode = settings.chat_job_store
    if mode in ("redis", "auto"):
        import redis

        client = redis.Redis.from_url(
            settings.redis_url, decode_responses=True, socket_connect_timeout=2, socket_timeout=5
        )
        if mode == "redis":
            return RedisJobStore(client, settings.chat_job_ttl_seconds)
        try:
            client.ping()
            logger.info("Chat jobs stored in Redis")
            return RedisJobStore(client, settings.chat_job_ttl_seconds)
        except Exception as exc:
            logger.warning(
                "Redis unavailable for chat jobs (%s); using %s, which only works within one container",
                exc,
                settings.chat_job_dir,
            )
    return FileJobStore(settings.chat_job_dir, settings.chat_job_ttl_seconds)


def start_job(store: Any, owner: str, run: Callable[[], Iterable[Dict[str, Any]]]) -> str:
    """Create a job, run the pipeline into it on a worker thread, and return its id."""
    job_id = uuid.uuid4().hex
    store.create(job_id, owner)

    def heartbeat(stop: threading.Event) -> None:
        while not stop.wait(HEARTBEAT_SECS):
            try:
                store.touch(job_id)
            except Exception as exc:
                logger.warning("Chat job %s heartbeat failed: %s", job_id, exc)

    def work() -> None:
        stop = threading.Event()
        threading.Thread(target=heartbeat, args=(stop,), name="chat-job-heartbeat", daemon=True).start()
        try:
            for event in run():
                store.append(job_id, event)
        except Exception as exc:
            logger.exception("Chat job %s failed: %s", job_id, exc)
            store.append(job_id, {"stage": "error", "error": str(exc)})
        finally:
            stop.set()
            store.finish(job_id)

    threading.Thread(target=work, name="chat-job", daemon=True).start()
    return job_id
