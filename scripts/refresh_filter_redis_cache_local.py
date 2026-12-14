from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import redis

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.filter_value_resolver import FILTER_COLUMNS
from app.snowflake_client import SnowflakeClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh Redis filter value cache directly from Snowflake.")
    parser.add_argument(
        "--table",
        default='"REDINGTON"."HEXA_DEV"."VW_GENAI_REVENUE_SUMMARY"',
        help="Table/view to scan for distinct filter values.",
    )
    parser.add_argument(
        "--user-email",
        default="Test.PBI@redingtongroup.com",
        help="EMAILID value used to scope distinct filter values.",
    )
    args = parser.parse_args()

    cache_key = settings.filter_cache_redis_key
    redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    client = SnowflakeClient(settings)
    values: dict[str, list[str]] = {}

    print(f"Redis URL: {settings.redis_url}", flush=True)
    print(f"Cache key: {cache_key}", flush=True)
    print(f"Source table: {args.table}", flush=True)
    print(f"EMAILID: {args.user_email}", flush=True)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print("Refreshing filter values directly from Snowflake...", flush=True)

    try:
        for index, column in enumerate(FILTER_COLUMNS, start=1):
            print(f"[{index}/{len(FILTER_COLUMNS)}] {column}: querying...", flush=True)
            started = time.perf_counter()
            column_values = client.fetch_distinct_column_values_for_email(
                args.table,
                column,
                args.user_email,
                max_rows=settings.filter_cache_max_values_per_column,
            )
            values[column] = column_values
            elapsed = time.perf_counter() - started
            print(
                f"[{index}/{len(FILTER_COLUMNS)}] {column}: {len(column_values)} values in {elapsed:.1f}s",
                flush=True,
            )
    finally:
        client.close()

    payload = {
        "epoch": int(time.time()),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "user_email": args.user_email,
        "values": values,
    }
    pipe = redis_client.pipeline()
    pipe.hset(
        cache_key,
        mapping={
            "epoch": str(payload["epoch"]),
            "updated_at": str(payload["updated_at"]),
            "user_email": args.user_email,
        },
    )
    for column, column_values in values.items():
        values_key = f"{cache_key}:values:{column}"
        pipe.delete(values_key)
        cleaned = [str(item) for item in column_values if str(item).strip()]
        if cleaned:
            pipe.rpush(values_key, *cleaned)
    pipe.execute()
    print(f"Done. Wrote Redis key {cache_key}", flush=True)


if __name__ == "__main__":
    main()
