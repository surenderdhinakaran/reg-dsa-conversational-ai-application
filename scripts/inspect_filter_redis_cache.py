from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone

import redis

try:
    from dotenv import load_dotenv
except Exception:
    def load_dotenv(*_args, **_kwargs) -> None:
        return None


FILTER_COLUMNS = (
    "CATEGORY",
    "GTM_DESC",
    "SUBGTM_DESC",
    "CUSTOMERNAME",
    "REGION_CLUSTER",
    "COUNTRYNAME",
    "BUSINESSBRAND",
    "SBU",
    "MISBUSINESSUNIT",
    "PRODUCTGROUP",
    "PRODUCT",
)


def _format_epoch(raw: object) -> str:
    try:
        epoch = int(raw or 0)
    except (TypeError, ValueError):
        return "unknown"
    if epoch <= 0:
        return "missing"
    return f"{epoch} ({datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()})"


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Inspect Redis filter value cache.")
    parser.add_argument("--redis-url", default=os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    parser.add_argument("--key", default=os.getenv("FILTER_CACHE_REDIS_KEY", "filter:value_cache"))
    parser.add_argument("--sample", type=int, default=20, help="Number of values to show per column.")
    parser.add_argument("--column", choices=FILTER_COLUMNS, help="Only print one column.")
    args = parser.parse_args()

    client = redis.Redis.from_url(args.redis_url, decode_responses=True)
    metadata = client.hgetall(args.key)

    print(f"Redis URL: {args.redis_url}")
    print(f"Cache key: {args.key}")
    if not metadata:
        print("Cache key not found. Run POST /api/chatbot/filters/cache/refresh first.")
        return

    print(f"Epoch: {_format_epoch(metadata.get('epoch'))}")
    if metadata.get("user_email"):
        print(f"User email: {metadata.get('user_email')}")

    columns = (args.column,) if args.column else FILTER_COLUMNS
    for column in columns:
        values_key = f"{args.key}:values:{column}"
        cleaned = [str(item) for item in client.lrange(values_key, 0, -1) if str(item).strip()]

        print()
        print(column)
        print(f"  key: {values_key}")
        print(f"  count: {len(cleaned)}")
        for value in cleaned[: max(args.sample, 0)]:
            print(f"  - {value}")


if __name__ == "__main__":
    main()
