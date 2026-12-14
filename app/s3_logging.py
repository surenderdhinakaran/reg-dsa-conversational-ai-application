"""Ship application logs to Amazon S3.

Each process buffers its formatted log lines and uploads them as a gzip-compressed
object every ``LOG_S3_FLUSH_SECONDS`` seconds, whenever the buffer grows past
``LOG_S3_MAX_BUFFER_BYTES``, and once more when the process exits. S3 objects
cannot be appended to, so every upload is a new object:

    s3://<LOG_S3_BUCKET>/<LOG_S3_PREFIX>/YYYY/MM/DD/<HHMMSS>-<host>-<pid>-<seq>.log.gz

Timestamps in the key are UTC. Console logging is unchanged; this handler is
added alongside it.

AWS credentials come from boto3's default chain (on EC2, the instance's IAM
role). ``LOG_S3_ACCESS_KEY_ID`` and ``LOG_S3_SECRET_ACCESS_KEY`` can be set
instead; they are used only for log uploads, so they never affect the
credentials used for Secrets Manager or anything else.

Logging must never take the application down: upload failures are reported on
stderr, unsent lines are kept (up to ``LOG_S3_MAX_PENDING_BYTES``, oldest
dropped first) and retried on the next flush.
"""
from __future__ import annotations

import atexit
import gzip
import logging
import os
import socket
import sys
import threading
from datetime import datetime, timezone
from typing import Any, Callable

_INTERNAL_LOGGERS = ("boto3", "botocore", "s3transfer", "urllib3")


def _is_internal(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in _INTERNAL_LOGGERS)


class S3LogHandler(logging.Handler):
    def __init__(
        self,
        bucket: str,
        prefix: str,
        client: Any,
        flush_seconds: float = 60.0,
        max_buffer_bytes: int = 5 * 1024 * 1024,
        max_pending_bytes: int = 50 * 1024 * 1024,
        start_thread: bool = True,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__()
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = client
        self.flush_seconds = flush_seconds
        self.max_buffer_bytes = max_buffer_bytes
        self.max_pending_bytes = max_pending_bytes
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._lines: list[str] = []
        self._size = 0
        self._seq = 0
        self._buffer_lock = threading.Lock()
        self._upload_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._in_upload = threading.local()
        self._host = socket.gethostname()
        self._thread: threading.Thread | None = None
        if start_thread:
            self._thread = threading.Thread(target=self._run, name="s3-log-shipper", daemon=True)
            self._thread.start()

    # -- logging.Handler -------------------------------------------------------

    def emit(self, record: logging.LogRecord) -> None:
        # Skip the AWS SDK's own logs and anything logged while uploading, which
        # would otherwise feed back into the buffer.
        if _is_internal(record.name) or getattr(self._in_upload, "active", False):
            return
        try:
            line = self.format(record)
        except Exception:
            self.handleError(record)
            return
        with self._buffer_lock:
            self._lines.append(line)
            self._size += len(line) + 1
            full = self._size >= self.max_buffer_bytes
        if full:
            self._wake.set()

    def flush(self) -> None:
        with self._upload_lock:
            with self._buffer_lock:
                if not self._lines:
                    return
                lines, self._lines, self._size = self._lines, [], 0
            body = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
            key = self._next_key()
            self._in_upload.active = True
            try:
                self.client.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=body,
                    ContentType="text/plain; charset=utf-8",
                    ContentEncoding="gzip",
                )
            except Exception as exc:
                self._requeue(lines)
                sys.stderr.write(f"S3 log upload to s3://{self.bucket}/{key} failed: {exc}\n")
            finally:
                self._in_upload.active = False

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=10)
        self.flush()
        super().close()

    # -- internals -------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.flush_seconds)
            self._wake.clear()
            self.flush()

    def _next_key(self) -> str:
        self._seq += 1
        now = self._now()
        name = f"{now:%H%M%S}-{self._host}-{os.getpid()}-{self._seq:05d}.log.gz"
        parts = [self.prefix] if self.prefix else []
        parts += [f"{now:%Y}", f"{now:%m}", f"{now:%d}", name]
        return "/".join(parts)

    def _requeue(self, lines: list[str]) -> None:
        with self._buffer_lock:
            combined = lines + self._lines
            size = sum(len(line) + 1 for line in combined)
            dropped = 0
            while combined and size > self.max_pending_bytes:
                size -= len(combined.pop(0)) + 1
                dropped += 1
            self._lines, self._size = combined, size
        if dropped:
            sys.stderr.write(f"S3 log shipping is behind; dropped {dropped} oldest log lines\n")


def configure_s3_logging(
    settings: Any,
    loggers: tuple[str, ...] = ("", "gunicorn.error", "gunicorn.access"),
    client_factory: Callable[..., Any] | None = None,
) -> S3LogHandler | None:
    """Attach an S3LogHandler when LOG_S3_BUCKET is configured.

    The handler goes on the root logger and on Gunicorn's loggers, which do not
    propagate to the root. Returns the handler, or None when S3 logging is off.
    """
    bucket = (getattr(settings, "log_s3_bucket", "") or "").strip()
    if not bucket:
        return None

    region = settings.log_s3_region or settings.aws_region or None
    client_kwargs: dict[str, Any] = {"region_name": region}
    if settings.log_s3_access_key_id and settings.log_s3_secret_access_key:
        client_kwargs["aws_access_key_id"] = settings.log_s3_access_key_id
        client_kwargs["aws_secret_access_key"] = settings.log_s3_secret_access_key

    if client_factory is None:
        import boto3  # Imported lazily so the dependency is only needed when used.

        client_factory = boto3.client
    client = client_factory("s3", **client_kwargs)

    handler = S3LogHandler(
        bucket=bucket,
        prefix=settings.log_s3_prefix,
        client=client,
        flush_seconds=settings.log_s3_flush_seconds,
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    for name in loggers:
        logging.getLogger(name).addHandler(handler)
    atexit.register(handler.close)
    logging.getLogger(__name__).info(
        "S3 log shipping enabled: s3://%s/%s (every %ss)",
        bucket,
        settings.log_s3_prefix.strip("/"),
        settings.log_s3_flush_seconds,
    )
    return handler
