"""Dry run of automatic price updates: read Google's Cloud Billing Catalog and show what
the app would store. Writes nothing.

Run on the server with the app's environment (PRICING_CATALOG_API_KEY set, or
Application Default Credentials):

    python scripts/check_price_catalog.py              # chat models only
    python scripts/check_price_catalog.py --all        # every Gemini model found

It prints, for each configured billing service (PRICING_CATALOG_SERVICES, default
"Vertex AI"):
- the per-1M-token prices parsed from the catalog, next to the bundled default
  (app/analytics/pricing/default_model_prices.json) for the same model and provider;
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="show every Gemini model, not just the chat models")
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
    try:
        prices, source = pc.fetch_catalog_prices(api_key=key, service_names=settings.pricing_catalog_services)
    except pc.CatalogError as exc:
        print(f"\nFAILED: {exc}")
        if getattr(exc, "permanent", False):
            print("Check: Cloud Billing API enabled in the key's project, key restricted to that API, "
                  "outbound HTTPS to cloudbilling.googleapis.com.")
        return 1
    finally:
        pc.parse_sku = original_parse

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
