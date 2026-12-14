"""Polled chat jobs: POST /chat/jobs starts the pipeline, GET /chat/jobs/{id}?since=N reads it.

The pipeline and other heavy modules are stand-ins, and jobs use the file store in a
temporary directory, so this exercises app/chat_jobs.py and its two routes only.
"""
import importlib
import os
import sys
import threading
import time
import types

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from app import chat_jobs  # noqa: E402

USER = "user@example.com"


def _load_api(monkeypatch, tmp_path, run_stream):
    stubs = {
        "app.auth": dict(
            create_access_token=lambda *a, **k: "token",
            get_current_user=lambda: {"email": USER},
            get_current_user_for_refresh=lambda: {"email": USER},
            lookup_user=lambda email: None,
        ),
        "app.filter_value_resolver": dict(FILTER_COLUMNS=[], FilterValueResolver=object),
        "app.pipeline": dict(run_text2sql=lambda *a, **k: {}, run_text2sql_stream=run_stream),
        "app.schema_loader": dict(load_schema_from_file=lambda path: []),
        "app.snowflake_client": dict(SnowflakeClient=object),
        "app.vector_store": dict(ingest_example_record=lambda **k: "id"),
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("API_PREFIX", raising=False)
    monkeypatch.setenv("CHAT_JOB_STORE", "file")
    monkeypatch.setenv("CHAT_JOB_DIR", str(tmp_path))
    for name in ("app.api", "app.config"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("app.api")


def _poll_until_done(client, job_id, since=0, timeout=5.0):
    events = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/chatbot/chat/jobs/{job_id}", params={"since": since}).json()
        events.extend(body["events"])
        since = body["next_since"]
        if body["done"]:
            return events
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_job_events_arrive_in_order_through_the_since_cursor(monkeypatch, tmp_path):
    release = threading.Event()

    def run_stream(question, **kwargs):
        yield {"stage": "status", "step": "generate_sql", "label": "Generating the query"}
        release.wait(5)
        yield {"stage": "answer", "answer": f"echo: {question}"}
        yield {"stage": "done"}

    api = _load_api(monkeypatch, tmp_path, run_stream)
    client = TestClient(api.app)

    start = client.post("/api/chatbot/chat/jobs", json={"question": "revenue"})
    assert start.status_code == 202
    job_id = start.json()["job_id"]
    assert start.json()["poll_interval_ms"] == 1000

    # The status event is readable while the pipeline is still running.
    deadline = time.time() + 5
    while True:
        first = client.get(f"/api/chatbot/chat/jobs/{job_id}")
        if first.json()["events"] or time.time() > deadline:
            break
        time.sleep(0.02)
    assert first.headers["cache-control"] == "no-store"
    assert first.json()["events"] == [{"stage": "status", "step": "generate_sql", "label": "Generating the query"}]
    assert first.json()["next_since"] == 1
    assert first.json()["done"] is False

    release.set()
    rest = _poll_until_done(client, job_id, since=1)
    assert rest == [{"stage": "answer", "answer": "echo: revenue"}, {"stage": "done"}]


def test_pipeline_exception_becomes_an_error_event(monkeypatch, tmp_path):
    def run_stream(question, **kwargs):
        yield {"stage": "status", "step": "execute_sql", "label": "Fetching the data"}
        raise RuntimeError("warehouse offline")

    api = _load_api(monkeypatch, tmp_path, run_stream)
    client = TestClient(api.app)
    job_id = client.post("/api/chatbot/chat/jobs", json={"question": "x"}).json()["job_id"]

    events = _poll_until_done(client, job_id)
    assert events[-1] == {"stage": "error", "error": "warehouse offline"}


def test_unknown_malformed_and_foreign_jobs_are_not_found(monkeypatch, tmp_path):
    api = _load_api(monkeypatch, tmp_path, lambda question, **kwargs: iter([{"stage": "done"}]))
    client = TestClient(api.app)
    job_id = client.post("/api/chatbot/chat/jobs", json={"question": "x"}).json()["job_id"]

    assert client.get(f"/api/chatbot/chat/jobs/{'0' * 32}").status_code == 404
    assert client.get("/api/chatbot/chat/jobs/..%2F..%2Fetc").status_code == 404

    api.app.dependency_overrides[api.get_current_user] = lambda: {"email": "someone.else@example.com"}
    assert client.get(f"/api/chatbot/chat/jobs/{job_id}").status_code == 404


def test_a_job_that_stops_checking_in_is_reported_failed(monkeypatch, tmp_path):
    api = _load_api(monkeypatch, tmp_path, lambda question, **kwargs: iter(()))
    store = api._get_chat_job_store()
    store.create("a" * 32, USER)
    old = time.time() - api.settings.chat_job_stale_seconds - 5
    os.utime(tmp_path / ("a" * 32) / "meta.json", (old, old))

    body = TestClient(api.app).get(f"/api/chatbot/chat/jobs/{'a' * 32}").json()
    assert body["done"] is True
    assert body["events"][-1]["stage"] == "error"
    assert body["next_since"] == 0


def test_file_store_ignores_a_half_written_last_line(tmp_path):
    store = chat_jobs.FileJobStore(str(tmp_path), ttl_seconds=3600)
    store.create("b" * 32, USER)
    store.append("b" * 32, {"stage": "status", "label": "one"})
    with open(tmp_path / ("b" * 32) / "events.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"stage": "sta')

    snapshot = store.read("b" * 32, 0)
    assert snapshot.events == [{"stage": "status", "label": "one"}]
    assert store.read("b" * 32, 1).events == []


def test_file_store_purges_expired_jobs_on_create(tmp_path):
    store = chat_jobs.FileJobStore(str(tmp_path), ttl_seconds=60)
    store.create("c" * 32, USER)
    old = time.time() - 120
    os.utime(tmp_path / ("c" * 32), (old, old))

    store.create("d" * 32, USER)
    assert not (tmp_path / ("c" * 32)).exists()
    assert (tmp_path / ("d" * 32)).exists()


def test_redis_store_round_trip():
    fakeredis = pytest.importorskip("fakeredis")
    store = chat_jobs.RedisJobStore(fakeredis.FakeRedis(decode_responses=True), ttl_seconds=60)
    store.create("e" * 32, USER)
    store.append("e" * 32, {"stage": "status", "label": "one"})
    store.append("e" * 32, {"stage": "done"})
    assert store.read("e" * 32, 0).finished is False
    store.finish("e" * 32)

    snapshot = store.read("e" * 32, 1)
    assert snapshot.owner == USER
    assert snapshot.finished is True
    assert snapshot.events == [{"stage": "done"}]
    assert store.read("f" * 32, 0) is None
