import gzip
import logging
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.s3_logging import S3LogHandler, configure_s3_logging

FIXED_NOW = datetime(2026, 9, 30, 14, 5, 9, tzinfo=timezone.utc)


class FakeS3:
    def __init__(self, fail_times=0):
        self.objects = []
        self.fail_times = fail_times

    def put_object(self, **kwargs):
        if self.fail_times:
            self.fail_times -= 1
            raise ConnectionError("network down")
        self.objects.append(kwargs)


def _lines(obj):
    return gzip.decompress(obj["Body"]).decode("utf-8").splitlines()


def _handler(client, **kwargs):
    handler = S3LogHandler(
        bucket="dsa-logs",
        prefix="dsa-chatbot/dev/",
        client=client,
        start_thread=False,
        now=lambda: FIXED_NOW,
        **kwargs,
    )
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    return handler


@pytest.fixture
def logger():
    log = logging.getLogger("test_s3_logging")
    log.setLevel(logging.INFO)
    log.propagate = False
    yield log
    log.handlers.clear()


def test_flush_uploads_gzip_object_with_dated_key(logger):
    s3 = FakeS3()
    handler = _handler(s3)
    logger.addHandler(handler)
    logger.info("first")
    logger.warning("second")
    handler.flush()

    assert len(s3.objects) == 1
    obj = s3.objects[0]
    assert obj["Bucket"] == "dsa-logs"
    assert obj["Key"].startswith("dsa-chatbot/dev/2026/09/30/140509-")
    assert obj["Key"].endswith("-00001.log.gz")
    assert obj["ContentEncoding"] == "gzip"
    assert _lines(obj) == ["INFO test_s3_logging: first", "WARNING test_s3_logging: second"]


def test_empty_buffer_uploads_nothing():
    s3 = FakeS3()
    _handler(s3).flush()
    assert s3.objects == []


def test_each_flush_is_a_new_object(logger):
    s3 = FakeS3()
    handler = _handler(s3)
    logger.addHandler(handler)
    logger.info("a")
    handler.flush()
    logger.info("b")
    handler.flush()
    keys = [obj["Key"] for obj in s3.objects]
    assert len(set(keys)) == 2
    assert keys[1].endswith("-00002.log.gz")


def test_failed_upload_is_retried_on_next_flush(logger, capsys):
    s3 = FakeS3(fail_times=1)
    handler = _handler(s3)
    logger.addHandler(handler)
    logger.info("kept")
    handler.flush()
    assert s3.objects == []
    assert "S3 log upload" in capsys.readouterr().err
    logger.info("later")
    handler.flush()
    assert _lines(s3.objects[0]) == ["INFO test_s3_logging: kept", "INFO test_s3_logging: later"]


def test_pending_lines_are_capped_oldest_first(logger, capsys):
    s3 = FakeS3(fail_times=1)
    handler = _handler(s3, max_pending_bytes=60)
    logger.addHandler(handler)
    for i in range(5):
        logger.info("line %d", i)
    handler.flush()
    assert "dropped" in capsys.readouterr().err
    handler.flush()
    kept = _lines(s3.objects[0])
    assert kept[-1].endswith("line 4")
    assert len(kept) < 5


def test_aws_sdk_logs_are_not_shipped():
    s3 = FakeS3()
    handler = _handler(s3)
    record = logging.LogRecord("botocore.endpoint", logging.INFO, __file__, 1, "sdk noise", None, None)
    handler.handle(record)
    handler.flush()
    assert s3.objects == []


def test_full_buffer_wakes_the_shipper(logger):
    handler = _handler(FakeS3(), max_buffer_bytes=10)
    logger.addHandler(handler)
    logger.info("this line is longer than ten bytes")
    assert handler._wake.is_set()


def _settings(**overrides):
    base = dict(
        log_s3_bucket="dsa-logs",
        log_s3_prefix="dsa-chatbot/dev",
        log_s3_region="",
        aws_region="me-central-1",
        log_s3_flush_seconds=60.0,
        log_s3_access_key_id="",
        log_s3_secret_access_key="",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_configure_is_off_without_bucket():
    calls = []
    assert configure_s3_logging(_settings(log_s3_bucket=""), client_factory=lambda *a, **k: calls.append(k)) is None
    assert calls == []


def test_configure_uses_role_by_default_and_attaches_handler():
    calls = []

    def factory(service, **kwargs):
        calls.append((service, kwargs))
        return FakeS3()

    handler = configure_s3_logging(_settings(), loggers=("test_s3_cfg",), client_factory=factory)
    try:
        assert calls == [("s3", {"region_name": "me-central-1"})]
        assert handler in logging.getLogger("test_s3_cfg").handlers
    finally:
        logging.getLogger("test_s3_cfg").removeHandler(handler)
        handler.close()


def test_configure_uses_dedicated_keys_when_given():
    calls = []

    def factory(service, **kwargs):
        calls.append(kwargs)
        return FakeS3()

    handler = configure_s3_logging(
        _settings(log_s3_region="eu-west-1", log_s3_access_key_id="AKIATEST", log_s3_secret_access_key="secret"),
        loggers=("test_s3_cfg_keys",),
        client_factory=factory,
    )
    try:
        assert calls == [
            {"region_name": "eu-west-1", "aws_access_key_id": "AKIATEST", "aws_secret_access_key": "secret"}
        ]
    finally:
        logging.getLogger("test_s3_cfg_keys").removeHandler(handler)
        handler.close()
