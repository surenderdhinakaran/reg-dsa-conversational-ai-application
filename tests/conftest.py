"""Shared test setup.

- Live price fetching is disabled; tests install a fixed price book instead.
  Those numbers are test fixtures, not real Google prices.
- The analytics journal goes to a temporary directory, never into the repo.
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("PRICING_CATALOG_ENABLED", "0")
os.environ.setdefault("PRICING_REGISTRY_ENABLED", "0")
os.environ.setdefault("PRICING_ENGINE_ENABLED", "0")
os.environ.setdefault("ANALYTICS_JOURNAL_DIR", tempfile.mkdtemp(prefix="analytics-journal-test-"))

import pytest  # noqa: E402

from app.analytics import pricing  # noqa: E402

TEST_PRICES = {
    "gemini-2.5-flash": pricing.ModelPrice(input_uncached=0.075, input_cached=0.01875, output=0.30),
    "gemini-2.5-pro": pricing.ModelPrice(input_uncached=1.25, input_cached=0.3125, output=5.00),
}


@pytest.fixture(autouse=True)
def _test_price_book():
    pricing.install_prices(TEST_PRICES, source="test fixture")
    yield
    pricing.install_prices(TEST_PRICES, source="test fixture")
