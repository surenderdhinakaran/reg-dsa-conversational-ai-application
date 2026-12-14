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


DEFAULT_OBJECT = "HEXA_DEV.VW_GENAI_NWC_SUMMARY"


def _resolve_settings(args: argparse.Namespace):
    overrides = {}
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
    if args.schema is not None:
        overrides["snowflake_schema"] = args.schema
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


def _describe_object(client: SnowflakeClient, object_name: str, max_rows: int) -> list[tuple]:
    last_error = None
    for kind in ("VIEW", "TABLE"):
        try:
            _, rows = client.execute(f"DESC {kind} {object_name}", max_rows)
            return rows
        except Exception as exc:
            last_error = exc
    raise last_error if last_error else RuntimeError(f"Failed to describe object: {object_name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print Snowflake schema details for an object (view/table).",
    )
    parser.add_argument(
        "--object",
        default=DEFAULT_OBJECT,
        help=f"Object to describe (default: {DEFAULT_OBJECT}).",
    )
    parser.add_argument("--account", help="Override SNOWFLAKE_ACCOUNT.")
    parser.add_argument("--user", help="Override SNOWFLAKE_USER.")
    parser.add_argument("--password", help="Override SNOWFLAKE_PASSWORD.")
    parser.add_argument("--warehouse", help="Override SNOWFLAKE_WAREHOUSE.")
    parser.add_argument("--database", help="Override SNOWFLAKE_DATABASE.")
    parser.add_argument("--schema", help="Override SNOWFLAKE_SCHEMA.")
    parser.add_argument("--role", help="Override SNOWFLAKE_ROLE.")
    parser.add_argument("--authenticator", help="Override SNOWFLAKE_AUTHENTICATOR.")
    parser.add_argument(
        "--prompt-password",
        action="store_true",
        help="Prompt for Snowflake password instead of using env value.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=max(settings.max_rows, 1000),
        help="Max rows to print from DESCRIBE output.",
    )
    args = parser.parse_args()

    effective_settings = _resolve_settings(args)
    client = SnowflakeClient(effective_settings)

    try:
        rows = _describe_object(client, args.object, args.max_rows)
    finally:
        client.close()

    print(f"Schema details for {args.object}")
    print("-" * (len(args.object) + 19))
    if not rows:
        print("No columns returned.")
        return

    for row in rows:
        col_name = row[0]
        col_type = row[1]
        nullable = row[3]
        default = row[4]
        print(f"- {col_name}: {col_type} | nullable={nullable} | default={default}")


if __name__ == "__main__":
    main()
