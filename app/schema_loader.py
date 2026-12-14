from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
from typing import Any, List

from .config import settings
from .snowflake_client import SnowflakeClient

def _table_base_name(name: str) -> str:
    if not name:
        return ""
    return name.split(".")[-1].strip()


def _normalize_table_name(name: str) -> str:
    return name.strip().lower()


def _table_name_variants(name: str) -> set[str]:
    normalized = _normalize_table_name(name)
    if not normalized:
        return set()
    parts = [part for part in normalized.split(".") if part]
    if not parts:
        return {normalized}

    variants = {normalized, parts[-1]}
    if len(parts) >= 2:
        variants.add(".".join(parts[-2:]))
    if len(parts) >= 3:
        variants.add(".".join(parts[-3:]))
    return variants


def _apply_allowlist(tables: List[dict[str, Any]]) -> List[dict[str, Any]]:
    allowlist = settings.schema_table_allowlist
    if not allowlist:
        return tables
    allowed: set[str] = set()
    for item in allowlist:
        allowed.update(_table_name_variants(item))

    filtered = []
    for table in tables:
        name = table.get("table") or table.get("name") or ""
        if _table_name_variants(name) & allowed:
            filtered.append(table)
    return filtered


def load_schema_from_file(path: str) -> List[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "tables" in data:
        return _apply_allowlist(data["tables"])
    if isinstance(data, list):
        return _apply_allowlist(data)
    raise ValueError("Schema file must be a list or a dict with 'tables'")


def load_schema_from_snowflake(client: SnowflakeClient) -> List[dict[str, Any]]:
    return _apply_allowlist(client.fetch_schema())


def build_insight_columns_map(tables: List[dict[str, Any]]) -> dict[str, List[str]]:
    preferred = [
        "EMAILID",
        "FINANCIALYEAR",
        "FY_MONTHNO",
        "SBU",
        "MISBUSINESSUNIT",
        "REGION_CLUSTER",
        "COUNTRYNAME",
        "BUSINESSBRAND",
        "CUSTOMERNAME",
        "CATEGORY",
        "GTM_DESC",
        "SUBGTM_DESC",
        "PRODUCTGROUP",
        "PRODUCT",
        "COMPANYNAME",
        "NETSALES_FP",
        "GROSSMARGIN_FP",
        "TRANSMARGIN_FP",
        "GM_AFTER_ALL_PROVISIONS_FP",
        "BUDGET",
        "CUSTOMERAR",
        "VENDORAR",
        "INVENTORYVALUE",
        "DUEAMOUNT",
        "OVERDUE",
        "OPENPOVALUE",
        "OPENSOVALUE",
    ]
    mapping: dict[str, List[str]] = {}
    for table in tables:
        full_name = (table.get("table") or table.get("name") or "").strip()
        if not full_name:
            continue
        schema_cols = [
            str(col.get("name") or "").strip()
            for col in table.get("columns", [])
            if str(col.get("name") or "").strip()
        ]
        by_upper = {col.upper(): col for col in schema_cols}
        configured = table.get("insight_columns")
        source = configured if isinstance(configured, list) and configured else preferred
        selected: list[str] = []
        for raw_col in source:
            col = by_upper.get(str(raw_col).strip().upper())
            if col and col not in selected:
                selected.append(col)
        for variant in _table_name_variants(full_name):
            mapping[variant] = selected
    return mapping


def load_few_shots(path: str) -> List[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    raise ValueError("Few-shot file must be a list")


def build_compact_schema_context(
    tables: List[dict[str, Any]],
    database: str,
    schema: str,
) -> str:
    if not tables:
        return ""

    lines: list[str] = []
    if database and schema:
        lines.append(f"Database: {database} Schema: {schema}")
    elif database:
        lines.append(f"Database: {database}")
    elif schema:
        lines.append(f"Schema: {schema}")

    lines.append("Tables:")
    table_names: list[str] = []
    table_desc_by_name: dict[str, str] = {}
    seen_tables: set[str] = set()
    for table in tables:
        name = table.get("table") or table.get("name") or ""
        full_name = name.strip()
        desc = (table.get("description") or "").strip()
        if desc and full_name and full_name not in table_desc_by_name:
            table_desc_by_name[full_name] = desc
        if full_name and full_name not in seen_tables:
            seen_tables.add(full_name)
            table_names.append(full_name)

    table_rank: dict[str, int] = {
        table_name: idx for idx, table_name in enumerate(table_names, start=1)
    }

    for table_name in table_names:
        desc = table_desc_by_name.get(table_name, "")
        if desc:
            lines.append(f"- {table_name} | {desc}")
        else:
            lines.append(f"- {table_name}")

    col_tables: OrderedDict[str, list[str]] = OrderedDict()
    col_desc_by_name: OrderedDict[str, str] = OrderedDict()
    for table in tables:
        name = table.get("table") or table.get("name") or ""
        full_name = name.strip()
        if not full_name:
            continue
        seen_cols: set[str] = set()
        for col in table.get("columns", []):
            col_name = (col.get("name") or "").strip()
            if not col_name or col_name in seen_cols:
                continue
            seen_cols.add(col_name)
            table_list = col_tables.setdefault(col_name, [])
            if full_name not in table_list:
                table_list.append(full_name)
            col_desc = (col.get("description") or "").strip()
            if col_desc and col_name not in col_desc_by_name:
                col_desc_by_name[col_name] = col_desc

    all_tables = tuple(table_names)
    common_cols: list[str] = []
    shared_scope_cols: OrderedDict[tuple[str, ...], list[str]] = OrderedDict()
    table_specific_cols: OrderedDict[str, list[str]] = OrderedDict()

    for col_name, table_list in col_tables.items():
        tables_sorted = tuple(sorted(table_list, key=lambda t: table_rank[t]))
        if tables_sorted == all_tables:
            common_cols.append(col_name)
            continue
        if len(tables_sorted) == 1:
            table_specific_cols.setdefault(tables_sorted[0], []).append(col_name)
            continue
        shared_scope_cols.setdefault(tables_sorted, []).append(col_name)

    def _append_wrapped_columns(header: str, cols: list[str]) -> None:
        chunk_size = 18
        for idx in range(0, len(cols), chunk_size):
            chunk = ", ".join(cols[idx : idx + chunk_size])
            suffix = "" if idx == 0 else " (cont.)"
            lines.append(f"- {header}{suffix}: {chunk}")

    if common_cols:
        lines.append("Common columns (ALL tables):")
        _append_wrapped_columns("ALL", common_cols)

    if shared_scope_cols:
        lines.append("Shared columns (scope -> columns):")
        for scope, cols in shared_scope_cols.items():
            _append_wrapped_columns(",".join(scope), cols)

    if table_specific_cols:
        lines.append("Table-specific columns:")
        for table_name in all_tables:
            cols = table_specific_cols.get(table_name, [])
            if cols:
                _append_wrapped_columns(table_name, cols)

    if col_desc_by_name:
        lines.append("Column notes (business meaning, units, conventions - read before filtering/aggregating):")
        for col_name, desc in col_desc_by_name.items():
            lines.append(f"- {col_name}: {desc}")

    return "\n".join(lines)
