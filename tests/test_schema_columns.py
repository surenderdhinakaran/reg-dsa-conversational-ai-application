from pathlib import Path

import pytest

from app.config import settings
from app.schema_loader import load_schema_from_file
from app.snowflake_client import SnowflakeClient


REQUIRED_COLUMNS = {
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
}


def _schema_tables_by_name() -> dict[str, set[str]]:
    schema_path = Path(__file__).resolve().parents[1] / "data" / "schema" / "schema_example.json"
    tables = load_schema_from_file(str(schema_path))
    return {
        str(table.get("table") or table.get("name") or "").strip().upper(): {
            str(column.get("name") or "").strip().upper()
            for column in table.get("columns", [])
            if str(column.get("name") or "").strip()
        }
        for table in tables
        if str(table.get("table") or table.get("name") or "").strip()
    }


def _live_schema_tables_by_name() -> dict[str, set[str]]:
    client = SnowflakeClient(settings)
    tables = client.fetch_schema()
    mapping = {
        str(table.get("table") or table.get("name") or "").strip().upper(): {
            str(column.get("name") or "").strip().upper()
            for column in table.get("columns", [])
            if str(column.get("name") or "").strip()
        }
        for table in tables
        if str(table.get("table") or table.get("name") or "").strip()
    }
    for table_name, columns in list(mapping.items()):
        mapping[table_name.split(".")[-1]] = columns
    return mapping


def test_crucial_columns_missing_matrix_matches_schema_file():
    tables = _schema_tables_by_name()

    expected_missing = {
        "HEXA_DEV.VW_GENAI_GROSSMARGIN_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_DIO_TABLE": set(),
        "HEXA_DEV.VW_GENAI_INVENTORY_SUMMARY": {"COMPANYNAME", "GTM_DESC", "SUBGTM_DESC"},
        "HEXA_DEV.VW_GENAI_PARTNERBACKLOG_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_RECEIVABLES_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_VENDORBACKLOG_SUMMARY": set(),
    }

    for table_name, missing_columns in expected_missing.items():
        assert table_name in tables, f"Missing table in schema file: {table_name}"
        actual_missing = REQUIRED_COLUMNS - tables[table_name]
        assert actual_missing == missing_columns, f"{table_name} missing {sorted(actual_missing)}"

    for table_name in [
        "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY",
        "HEXA_DEV.VW_GENAI_NWC_SUMMARY",
    ]:
        assert table_name in tables, f"Missing table in schema file: {table_name}"
        assert REQUIRED_COLUMNS <= tables[table_name], f"{table_name} is missing crucial columns: {sorted(REQUIRED_COLUMNS - tables[table_name])}"


def test_crucial_columns_missing_matrix_matches_live_snowflake_schema():
    required_settings = [
        settings.snowflake_account,
        settings.snowflake_user,
        settings.snowflake_warehouse,
        settings.snowflake_database,
        settings.snowflake_schema,
    ]
    if settings.snowflake_auth_method.strip().lower() in {"aws_secrets_key_pair", "aws_secret_key_pair", "key_pair_aws_secret"}:
        required_settings.extend([settings.aws_secret_name, settings.aws_region])
    else:
        required_settings.append(settings.snowflake_password)

    if not all(required_settings):
        pytest.skip("Snowflake credentials are not configured in this environment")

    tables = _live_schema_tables_by_name()

    expected_missing = {
        "HEXA_DEV.VW_GENAI_GROSSMARGIN_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_DIO_TABLE": set(),
        "HEXA_DEV.VW_GENAI_INVENTORY_SUMMARY": {"COMPANYNAME", "GTM_DESC", "SUBGTM_DESC"},
        "HEXA_DEV.VW_GENAI_PARTNERBACKLOG_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_RECEIVABLES_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_VENDORBACKLOG_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY": set(),
        "HEXA_DEV.VW_GENAI_NWC_SUMMARY": set(),
    }

    failures: list[str] = []
    for table_name, missing_columns in expected_missing.items():
        table_columns = tables.get(table_name) or tables.get(table_name.split(".")[-1])
        if table_columns is None:
            failures.append(f"{table_name}: table not found in live Snowflake schema")
            continue
        actual_missing = REQUIRED_COLUMNS - table_columns
        if actual_missing != missing_columns:
            failures.append(
                f"{table_name}: expected missing {sorted(missing_columns)}, actual missing {sorted(actual_missing)}"
            )

    assert not failures, "\n".join(failures)