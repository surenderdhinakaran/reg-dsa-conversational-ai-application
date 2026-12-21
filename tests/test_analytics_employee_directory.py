"""Employee name/department/country lookup for new questions."""

from __future__ import annotations

import pytest

from app.analytics import employee_directory, user_directory
from app.analytics.user_directory import UserAttributes


@pytest.fixture(autouse=True)
def _reset_directory():
    yield
    user_directory.register_provider(None)


def test_provider_maps_snowflake_row_and_lookup_caches_it():
    calls = []

    def fetch(email):
        calls.append(email)
        return {"name": "Asha K", "department": "Credit Control", "work_country": "UAE"}

    user_directory.register_provider(employee_directory.make_provider(fetch))
    first = user_directory.lookup("Asha@Example.com")
    assert first == UserAttributes(name="Asha K", department="Credit Control", work_country="UAE")
    assert user_directory.lookup("asha@example.com") == first
    assert calls == ["asha@example.com"]


def test_failing_or_missing_lookup_leaves_fields_empty():
    def boom(email):
        raise RuntimeError("no access")

    user_directory.register_provider(employee_directory.make_provider(boom))
    assert user_directory.lookup("x@example.com") == UserAttributes()
    user_directory.register_provider(employee_directory.make_provider(lambda e: None))
    assert user_directory.lookup("y@example.com") == UserAttributes()
