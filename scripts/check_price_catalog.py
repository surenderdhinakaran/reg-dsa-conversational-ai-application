"""Dry run of automatic price updates: read Google's Cloud Billing Catalog and show what
the app would store. Writes nothing.

Run on the server with the app's environment (PRICING_CATALOG_API_KEY set, or
Application Default Credentials):

    python scripts/check_price_catalog.py              # chat models only
    python scripts/check_price_catalog.py --all        # every Gemini model found
    python scripts/check_price_catalog.py --since 24   # also test the price-timeline read

It prints, for each configured billing service (PRICING_CATALOG_SERVICES, default
"Vertex AI"):
- the per-1M-token prices parsed from the catalog, next to the bundled default
  (app/analytics/pricing/default_model_prices.json) for the same model and provider;
- the context-cache storage rate (per 1M token-hours) and the text-embedding rate
  (per 1M characters), and whether each is close enough to the stored rate to be used;
- with ``--since HOURS``: whether the API accepts the timeline read the app uses
  (``startTime``) and when each price took effect;
- Gemini SKUs for those models that were skipped (batch, image, audio, ...), so the
  matching can be checked against Google's real SKU names.

Exit code 0 = catalog read and every chat model priced; 1 = something to fix.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analytics.pricing import catalog as pc  # noqa: E402
from app.config import settings  # noqa: E402


def _bundled(provider: str) -> dict[str, dict]:
    path = Path(__file__).resolve().parents[1] / "app" / "analytics" / "pricing" / "default_model_prices.json"
    entries = json.loads(path.read_text())["models"]
    out: dict[str, dict] = {}
    for e in entries:  # latest undated/dated entry per model for this provider
        if (e.get("provider") or "google") == provider and not e.get("effective_from"):
            out[e["model"]] = e
    return out


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


def _usable(catalog: float | None, stored: float | None) -> str:
    """Whether the app would use the catalog value (within PRICING_CATALOG_MAX_CHANGE, at least 5x)."""
    if catalog is None:
        return "not in catalog: stored rate used"
    if not stored:
        return "no stored rate to check against: not used"
    limit = max(settings.pricing_catalog_max_change, 5.0)
    if 1 / limit <= catalog / stored <= limit:
        return "used" if abs(catalog - stored) < 1e-12 else "used (differs from stored)"
    return "NOT used: unit looks different, stored rate stays"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="show every Gemini model, not just the chat models")
    parser.add_argument("--since", type=float, metavar="HOURS", help="also read the price timeline of the last HOURS")
    args = parser.parse_args()

    chat_models = {settings.gemini_fast_model, settings.gemini_complex_model}
    key = settings.pricing_catalog_api_key or None
    print(f"Credentials: {'PRICING_CATALOG_API_KEY' if key else 'Application Default Credentials'}")
    print(f"Services: {settings.pricing_catalog_services}")

    skipped: list[str] = []
    original_parse = pc.parse_sku

    def parse(sku):  # remember Gemini SKUs that were not used, to check the matching
        parsed = original_parse(sku)
        description = str(sku.get("description") or "")
        if parsed is None and any(m.replace("gemini-", "Gemini ").replace("-", " ").lower()
                                  in description.lower().replace("-", " ") for m in chat_models):
            skipped.append(description)
        return parsed

    pc.parse_sku = parse
    start_time = None
    if args.since:
        from datetime import UTC, datetime, timedelta

        start_time = pc.catalog_start_time((datetime.now(UTC) - timedelta(hours=args.since)).isoformat())
        print(f"Timeline read: startTime={start_time}")
    timeline_refused = []
    original_fetch = pc._fetch

    def fetch(api_key, service_names, http_get, base_url, start):
        try:
            return original_fetch(api_key, service_names, http_get, base_url, start)
        except pc.CatalogError as exc:
            if start:
                timeline_refused.append(str(exc))
            raise

    pc._fetch = fetch
    try:
        prices, source = pc.fetch_catalog_prices(
            api_key=key, service_names=settings.pricing_catalog_services, start_time=start_time
        )
    except pc.CatalogError as exc:
        print(f"\nFAILED: {exc}")
        if getattr(exc, "permanent", False):
            print("Check: Cloud Billing API enabled in the key's project, key restricted to that API, "
                  "outbound HTTPS to cloudbilling.googleapis.com.")
        return 1
    finally:
        pc.parse_sku = original_parse
        pc._fetch = original_fetch

    print(f"OK: {source}\n")
    print(f"{'model':24} {'provider':14} {'input':>8} {'cached':>8} {'output':>8} {'>200k in':>9} {'>200k out':>9}   bundled default (in/cached/out)")
    found = set()
    for model, p in sorted(prices, key=lambda item: (item[1].provider or "", item[0])):
        if not args.all and model not in chat_models:
            continue
        found.add(model)
        seed = _bundled(p.provider or "google").get(model)
        seed_txt = f"{_fmt(seed['input'])}/{_fmt(seed.get('cached_input'))}/{_fmt(seed['output'])}" if seed else "none"
        same = seed and abs(seed["input"] - p.input_uncached) < 1e-9 and abs(seed["output"] - p.output) < 1e-9
        flag = "" if not seed else ("  same" if same else "  DIFFERENT -> catalog will be used")
        print(f"{model:24} {p.provider or '-':14} {_fmt(p.input_uncached):>8} {_fmt(p.input_cached):>8} "
              f"{_fmt(p.output):>8} {_fmt(p.long_input_uncached):>9} {_fmt(p.long_output):>9}   {seed_txt}{flag}")

    print(f"\n{'cache storage':24} {'provider':14} {'catalog':>8} {'stored':>8}   (USD per 1M token-hours)")
    for model, p in sorted(prices, key=lambda item: (item[1].provider or "", item[0])):
        if model in chat_models or (args.all and p.storage_per_million_hour is not None):
            seed = _bundled(p.provider or "google").get(model) or {}
            print(f"{model:24} {p.provider or '-':14} {_fmt(p.storage_per_million_hour):>8} "
                  f"{_fmt(seed.get('storage_per_hour')):>8}   {_usable(p.storage_per_million_hour, seed.get('storage_per_hour'))}")
    print(f"\n{'embedding':24} {'provider':14} {'catalog':>8} {'stored':>8}   (USD per 1M characters)")
    embedding = [(m, p) for m, p in prices if p.billing_unit == "character"]
    for model, p in embedding:
        seed = _bundled(p.provider or "google").get(model) or {}
        print(f"{model:24} {p.provider or '-':14} {_fmt(p.input_uncached):>8} {_fmt(seed.get('input')):>8}   "
              f"{_usable(p.input_uncached, seed.get('input'))}")
    if not embedding:
        print("  no 'Embeddings for Text' SKU found: the stored rate stays in use")

    if args.since:
        if timeline_refused:
            print(f"\nTimeline read REFUSED, the app falls back to latest prices: {timeline_refused[0]}")
        else:
            print("\nTimeline read accepted. Price effective times (UTC):")
            for model, p in sorted(prices):
                if model in chat_models or p.billing_unit == "character":
                    print(f"  {model:24} {p.provider or '-':14} {p.effective_from or '-'}")

    missing = sorted(chat_models - found)
    if missing:
        print(f"\nNOT FOUND in the catalog: {missing}. These keep their bundled/manual price.")
    if skipped:
        print("\nSkipped Gemini SKUs for the chat models (expected: batch, image, audio, tuning, ...):")
        for description in sorted(set(skipped))[:40]:
            print(f"  - {description}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
