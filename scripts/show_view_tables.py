import argparse
import getpass
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.snowflake_client import SnowflakeClient


LOCAL_OVERRIDES = {
    "snowflake_account": "",
    "snowflake_user": "",
    "snowflake_password": "",
    "snowflake_warehouse": "",
    "snowflake_database": "",
    "snowflake_schema": "",
    "snowflake_role": "",
    "snowflake_authenticator": "",
}



SQL_QUERY = """
SELECT
    FINANCIALYEAR,
    SUM(BUDGET) AS BUDGET,
    SUM(NETSALES_FP) REVENUE
FROM HEXA_DEV.VW_GENAI_NWC_SUMMARY
WHERE emailid = 'Test.PBI@redingtongroup.com'
  AND YEAR_RANK IS NOT NULL
  AND UPPER(COALESCE(REGION_CLUSTER, 'Others')) IN (
    'QATAR',
    'ROW',
    'ROME',
    'UAE',
    'SAUDI',
    'SOUTH AFRICA',
    'TURKEY',
    'WEST & FRENCH',
    'NORTH AFRICA',
    'EAST AFRICA',
    'EGYPT',
    'OTHERS'
  )
GROUP BY FINANCIALYEAR
ORDER BY FINANCIALYEAR, BUDGET DESC
"""


def _resolve_settings(args: argparse.Namespace):
    overrides = {key: value for key, value in LOCAL_OVERRIDES.items() if value}

    if args.account is not None:
        overrides["snowflake_account"] = args.account
    if args.user is not None:
        overrides["snowflake_user"] = args.user
    if args.password is not None:
        overrides["snowflake_password"] = args.password
    if args.warehouse is not None:
        overrides["snowflake_warehouse"] = args.warehouse
    if args.database is not None:
        overrides["snowflake_database"] = args.database
    if args.role is not None:
        overrides["snowflake_role"] = args.role
    if args.authenticator is not None:
        overrides["snowflake_authenticator"] = args.authenticator

    password_missing = not overrides.get("snowflake_password") and not settings.snowflake_password
    if args.prompt_password or password_missing:
        password = getpass.getpass("Snowflake password: ").strip()
        if password:
            overrides["snowflake_password"] = password

    return replace(settings, **overrides) if overrides else settings


def _print_table(columns: list[str], rows: list[tuple]) -> None:
    widths = [len(col) for col in columns]
    for row in rows:
        for idx, col in enumerate(row):
            widths[idx] = max(widths[idx], len(str(col) if col is not None else ""))

    header = " | ".join(col.ljust(widths[idx]) for idx, col in enumerate(columns))
    divider = "-+-".join("-" * width for width in widths)
    print(header)
    print(divider)
    for row in rows:
        print(
            " | ".join(
                (str(col) if col is not None else "").ljust(widths[idx])
                for idx, col in enumerate(row)
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the fixed financial summary query for VW_GENAI_NWC_SUMMARY.",
    )
    parser.add_argument("--account", help="Override SNOWFLAKE_ACCOUNT.")
    parser.add_argument("--user", help="Override SNOWFLAKE_USER.")
    parser.add_argument("--password", help="Override SNOWFLAKE_PASSWORD.")
    parser.add_argument("--warehouse", help="Override SNOWFLAKE_WAREHOUSE.")
    parser.add_argument("--database", help="Override SNOWFLAKE_DATABASE.")
    parser.add_argument("--role", help="Override SNOWFLAKE_ROLE.")
    parser.add_argument("--authenticator", help="Override SNOWFLAKE_AUTHENTICATOR.")
    parser.add_argument(
        "--prompt-password",
        action="store_true",
        help="Prompt for the Snowflake password instead of using the env value.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=settings.max_rows,
        help="Max rows to print (defaults to MAX_ROWS).",
    )
    args = parser.parse_args()

    effective_settings = _resolve_settings(args)
    client = SnowflakeClient(effective_settings)
    columns, rows = client.execute(SQL_QUERY, args.max_rows)
    if not rows:
        print("No rows returned.")
        return

    _print_table(columns, rows)


if __name__ == "__main__":
    main()
