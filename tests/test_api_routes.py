"""The API is served under API_PREFIX (default /api/chatbot), with /health also at the root.

Heavy modules (pipeline, Snowflake, Qdrant, auth) are replaced with stand-ins for the
duration of each test, so this only exercises routing in app/api.py.
"""
import importlib
import sys
import types

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

EXPECTED = {
    ("GET", "/health"),
    ("POST", "/auth/login"),
    ("POST", "/auth/refresh"),
    ("POST", "/chat"),
    ("POST", "/chat/stream"),
    ("POST", "/chat/jobs"),
    ("GET", "/chat/jobs/{job_id}"),
    ("GET", "/filters/companies"),
    ("POST", "/filters/cache/refresh"),
    ("POST", "/vector/examples/ingest"),
    ("GET", "/analytics/filters"),
    ("GET", "/analytics/overview/kpis"),
    ("GET", "/analytics/overview/trends"),
    ("GET", "/analytics/overview/breakdowns"),
    ("GET", "/analytics/overview/top-users"),
    ("GET", "/analytics/cost/kpis"),
    ("GET", "/analytics/cost/trends"),
    ("GET", "/analytics/cost/model-mix"),
    ("GET", "/analytics/cost/pipeline-steps"),
    ("GET", "/analytics/cost/token-composition"),
    ("GET", "/analytics/cost/expensive-questions"),
    ("GET", "/analytics/conversations"),
    ("GET", "/analytics/conversations/{turn_id}"),
    ("GET", "/analytics/export/{report_type}"),
    ("GET", "/analytics/pricing/status"),
    ("GET", "/analytics/cost/model-routing"),
    ("GET", "/analytics/pricing/models"),
    ("GET", "/analytics/pricing/models/{model}/history"),
    ("POST", "/analytics/pricing/models"),
    ("PUT", "/analytics/pricing/aliases/{alias}"),
    ("DELETE", "/analytics/pricing/aliases/{alias}"),
    ("POST", "/analytics/pricing/reprice"),
    ("POST", "/feedback"),
}


_RELOADED = ("app.api", "app.config", "app.routers.analytics")


@pytest.fixture(autouse=True)
def _restore_reloaded_modules():
    """_load_api re-imports these modules against stubs; put the real ones back afterwards
    so later tests in the same run do not get a copy wired to the stub auth/config."""
    saved = {name: sys.modules.get(name) for name in _RELOADED}
    yield
    for name, module in saved.items():
        parent_name, _, attr = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if module is None:
            sys.modules.pop(name, None)
            if parent is not None and hasattr(parent, attr):
                delattr(parent, attr)
        else:
            sys.modules[name] = module
            if parent is not None:
                setattr(parent, attr, module)


def _load_api(monkeypatch, prefix=None):
    stubs = {
        "app.auth": dict(
            create_access_token=lambda *a, **k: "token",
            get_current_user=lambda: {"email": "user@example.com"},
            get_current_user_for_refresh=lambda: {"email": "user@example.com"},
            lookup_user=lambda email: None,
        ),
        "app.filter_value_resolver": dict(FILTER_COLUMNS=[], FilterValueResolver=object),
        "app.pipeline": dict(run_text2sql=lambda *a, **k: {}, run_text2sql_stream=lambda *a, **k: iter(())),
        "app.schema_loader": dict(load_schema_from_file=lambda path: []),
        "app.snowflake_client": dict(SnowflakeClient=object),
        "app.vector_store": dict(ingest_example_record=lambda **k: "id"),
    }
    for name, attrs in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    if prefix is None:
        monkeypatch.delenv("API_PREFIX", raising=False)
    else:
        monkeypatch.setenv("API_PREFIX", prefix)
    for name in _RELOADED:
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module("app.api")


def _paths(app):
    return {(method.upper(), path) for path, ops in app.openapi()["paths"].items() for method in ops}


def test_default_prefix_is_api_chatbot(monkeypatch):
    api = _load_api(monkeypatch)
    expected = {(m, f"/api/chatbot{p}") for m, p in EXPECTED} | {("GET", "/health")}
    assert _paths(api.app) == expected

    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/api/chatbot/health").json() == {"status": "ok"}
    assert client.get("/api/chatbot/docs").status_code == 200
    assert client.post("/api/chat", json={"question": "x"}).status_code == 404


@pytest.mark.parametrize("raw", ["/api", "api/", "/api/"])
def test_prefix_is_configurable_and_normalised(monkeypatch, raw):
    api = _load_api(monkeypatch, raw)
    expected = {(m, f"/api{p}") for m, p in EXPECTED} | {("GET", "/health")}
    assert _paths(api.app) == expected
