from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.snowflake_client import SnowflakeClient


REQUIRED_COLUMNS = [
    "COUNTRYNAME",
    "REGION_CLUSTER",
    "BUSINESSBRAND",
    "COMPANYNAME",
    "SBU",
    "MISBUSINESSUNIT",
    "CUSTOMERNAME",
    "CATEGORY",
    "PRODUCTGROUP",
    "PRODUCT",
    "GTM_DESC",
    "SUBGTM_DESC",
]

TARGET_TABLES = [
    "HEXA_DEV.VW_GENAI_GROSSMARGIN_SUMMARY",
    "HEXA_DEV.VW_GENAI_DIO_TABLE",
    "HEXA_DEV.VW_GENAI_INVENTORY_SUMMARY",
    "HEXA_DEV.VW_GENAI_PARTNERBACKLOG_SUMMARY",
    "HEXA_DEV.VW_GENAI_RECEIVABLES_SUMMARY",
    "HEXA_DEV.VW_GENAI_VENDORBACKLOG_SUMMARY",
    "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY",
    "HEXA_DEV.VW_GENAI_NWC_SUMMARY",
]


def _build_table_index(client: SnowflakeClient) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for table in client.fetch_schema():
        raw_name = str(table.get("table") or table.get("name") or "").strip().upper()
        if not raw_name:
            continue
        columns = {
            str(column.get("name") or "").strip().upper()
            for column in table.get("columns", [])
            if str(column.get("name") or "").strip()
        }
        index[raw_name] = columns
        index[raw_name.split(".")[-1]] = columns
    return index


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify crucial columns on the live Snowflake schema used by the app.",
    )
    parser.parse_args()

    client = SnowflakeClient(settings)
    try:
        table_index = _build_table_index(client)
    finally:
        client.close()

    failures: list[str] = []
    required_set = set(REQUIRED_COLUMNS)

    print("Live Snowflake schema check")
    print(f"Database: {settings.snowflake_database}")
    print(f"Schema: {settings.snowflake_schema}")
    print()

    for table_name in TARGET_TABLES:
        columns = table_index.get(table_name) or table_index.get(table_name.split(".")[-1])
        if columns is None:
            failures.append(f"{table_name}: table not found")
            print(f"{table_name}: table not found")
            continue

        missing = sorted(required_set - columns)
        if missing:
            failures.append(f"{table_name}: missing {', '.join(missing)}")
            print(f"{table_name}: missing {', '.join(missing)}")
        else:
            print(f"{table_name}: OK")

    print()
    if failures:
        print("Summary: missing columns or tables were found.")
        return 1

    print("Summary: all target tables contain the required columns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())