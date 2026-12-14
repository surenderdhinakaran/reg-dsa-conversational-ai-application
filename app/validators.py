from __future__ import annotations

import re
from typing import Iterable, Tuple

FORBIDDEN_KEYWORDS = {
    "insert",
    "update",
    "delete",
    "merge",
    "drop",
    "alter",
    "create",
    "truncate",
    "call",
    "copy",
    "grant",
    "revoke",
}

SELECT_RE = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
LIMIT_RE = re.compile(r"\blimit\s+(\d+)\b", re.IGNORECASE)
EMAIL_FILTER_RE = re.compile(
    r"\bwhere\b[\s\S]*\b\"?emailid\"?\b\s*(?:=|!=|<>|\bin\b|\blike\b|\bilike\b|\bis\b)",
    re.IGNORECASE,
)
COMPANY_FILTER_RE = re.compile(
    r"\bwhere\b[\s\S]*\b\"?companyname\"?\b\s*(?:=|!=|<>|\bin\b|\blike\b|\bilike\b|\bis\b)",
    re.IGNORECASE,
)
TABLE_REF_RE = re.compile(r"\b(?:from|join)\b\s+([a-zA-Z0-9_.$\"]+)", re.IGNORECASE)
_TABLE_ALIAS_RE = re.compile(r"\s*(?:as\s+)?([A-Za-z_][A-Za-z0-9_]*)\b", re.IGNORECASE)
_ALIAS_BLOCKING_WORDS = {
    "where", "join", "on", "inner", "left", "right", "full", "cross",
    "group", "order", "having", "qualify", "limit", "window", "union",
    "intersect", "except", "using",
}
CTE_NAME_RE = re.compile(r"(?:\bwith\b|,)\s*([a-zA-Z_][a-zA-Z0-9_$]*)\s+\bas\b\s*\(", re.IGNORECASE)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _strip_sql_comments(sql: str) -> str:
    """Blank out -- line comments and /* */ block comments before any
    regex-based scanning. Prose inside a comment (e.g. "-- ... from the most
    recent year ...") can otherwise be mistaken for real SQL tokens, e.g.
    TABLE_REF_RE matching "from the" and rejecting valid SQL as using a
    disallowed table named "the"."""
    without_block = _BLOCK_COMMENT_RE.sub(" ", sql)
    return _LINE_COMMENT_RE.sub(" ", without_block)


def _strip_string_literals(sql: str) -> str:
    """Blank out single-quoted string literals ('' escapes included) for table-reference
    scanning only. Label text such as 'Prioritize collections from customers ...' otherwise
    reads as "from customers" and rejects valid SQL as using a disallowed table. A literal can
    never be a table reference; IDENTIFIER('...') / TABLE(...) are still caught by their
    function names. The forbidden-keyword check deliberately keeps scanning literals."""
    return _STRING_LITERAL_RE.sub("''", sql)


def _contains_forbidden(sql: str) -> str | None:
    lowered = sql.lower()
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", lowered):
            return kw
    return None


def _normalize_table_token(token: str) -> str:
    return token.strip().strip('"').lower()


def _table_name_variants(name: str) -> set[str]:
    normalized = _normalize_table_token(name)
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


def _extract_table_refs(sql: str) -> set[str]:
    refs: set[str] = set()
    for match in TABLE_REF_RE.finditer(_strip_string_literals(_strip_sql_comments(sql))):
        token = match.group(1).strip()
        if not token or token.startswith("("):
            continue
        refs.add(token)
    return refs


def _extract_cte_names(sql: str) -> set[str]:
    names: set[str] = set()
    for match in CTE_NAME_RE.finditer(_strip_string_literals(_strip_sql_comments(sql))):
        name = match.group(1).strip().lower()
        if name:
            names.add(name)
    return names


def validate_sql(
    sql: str,
    allowed_tables: Iterable[str] | None = None,
    require_company_filter: bool = False,
) -> Tuple[bool, str | None]:
    if not sql or not sql.strip():
        return False, "Empty SQL"
    stripped_sql = _strip_sql_comments(sql)
    if not SELECT_RE.search(stripped_sql):
        return False, "Only SELECT or WITH queries are allowed"
    forbidden = _contains_forbidden(stripped_sql)
    if forbidden:
        return False, f"Forbidden keyword detected: {forbidden}"
    if not EMAIL_FILTER_RE.search(stripped_sql):
        return False, "Missing required EMAILID filter (EMAILID = '<email>')"
    if require_company_filter and not COMPANY_FILTER_RE.search(stripped_sql):
        return False, "Missing required COMPANYNAME filter (COMPANYNAME = '<company>')"
    if allowed_tables:
        allowed: set[str] = set()
        for table in allowed_tables:
            allowed.update(_table_name_variants(table))
        cte_names = _extract_cte_names(sql)
        referenced_tables = _extract_table_refs(sql)
        for ref in referenced_tables:
            ref_normalized = _normalize_table_token(ref)
            ref_base = ref_normalized.split(".")[-1]
            if ref_normalized in cte_names or ref_base in cte_names:
                continue
            if not (_table_name_variants(ref) & allowed):
                return False, f"Query uses disallowed table: {ref}"
    return True, None


def apply_limit(sql: str, max_rows: int) -> str:
    cleaned = sql.strip().rstrip(";")
    match = LIMIT_RE.search(cleaned)
    if match:
        limit_value = int(match.group(1))
        if limit_value <= max_rows:
            return cleaned
        return LIMIT_RE.sub(f"LIMIT {max_rows}", cleaned, count=1)
    return f"{cleaned} LIMIT {max_rows}"


def validate_forecast_sql_contract(sql: str, contract: dict | None = None) -> Tuple[bool, str | None]:
    if not sql or not sql.strip():
        return False, "Empty SQL"
    normalized = sql.lower().replace('"', "")
    required_columns = ["FINANCIALYEAR", "FY_MONTHNO"]
    if isinstance(contract, dict):
        dynamic_required = contract.get("required_columns")
        if isinstance(dynamic_required, list):
            cleaned = [str(item).strip().upper() for item in dynamic_required if str(item).strip()]
            if cleaned:
                required_columns = cleaned

    if "FINANCIALYEAR" in required_columns and "financialyear" not in normalized:
        return False, "Forecast query must select FINANCIALYEAR"

    fy_month_required = "FY_MONTHNO" in required_columns or "MAX_FY_MONTHNO" in required_columns
    if fy_month_required and "fy_monthno" not in normalized and "max_fy_monthno" not in normalized:
        return False, "Forecast query must select FY_MONTHNO (or MAX_FY_MONTHNO)"

    for col in required_columns:
        col_norm = col.lower()
        if col in {"FINANCIALYEAR", "FY_MONTHNO", "MAX_FY_MONTHNO"}:
            continue
        if col_norm not in normalized:
            return False, f"Forecast query must include required column: {col}"
    return True, None


_BOUNDARY_RE = re.compile(
    r"^\s*(group\s+by|order\s+by|having|qualify|limit|window|union\b|intersect\b|except\b)\b",
    re.IGNORECASE,
)
_WHERE_TOKEN_RE = re.compile(r"\bwhere\b", re.IGNORECASE)


def _extract_first_where(sql: str) -> str | None:
    match = _WHERE_TOKEN_RE.search(sql)
    if not match:
        return None
    start = match.end()
    depth = 0
    i = start
    while i < len(sql):
        ch = sql[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and _BOUNDARY_RE.match(sql[i:]):
            break
        i += 1
    clause = sql[start:i].strip().rstrip(";").strip()
    return clause or None


def _quote_ident(name: str) -> str:
    cleaned = name.strip().strip('"')
    if not cleaned:
        return ""
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cleaned):
        return cleaned
    return '"' + cleaned.replace('"', '""') + '"'


_WITH_START_RE = re.compile(r"^\s*with\b", re.IGNORECASE)
_CTE_HEAD_RE = re.compile(r"\s*,?\s*[a-zA-Z_][a-zA-Z0-9_$]*\s+as\s*\(", re.IGNORECASE)


def _split_cte_prefix(sql: str) -> tuple[str, str]:
    """Split a query into (cte_prefix, outer_query).

    cte_prefix is the verbatim leading `WITH name AS (...), name2 AS (...)`
    block (empty string if the query has no top-level WITH clause); outer_query
    is everything from the final SELECT onward. Used so callers can scan the
    OUTER query for its real FROM/WHERE instead of accidentally matching the
    FROM/WHERE of the first CTE body (which starts earlier in the text and
    usually has a narrower, unrelated filter)."""
    match = _WITH_START_RE.match(sql)
    if not match:
        return "", sql
    pos = match.end()
    n = len(sql)
    while True:
        head = _CTE_HEAD_RE.match(sql, pos)
        if not head:
            break
        depth = 1
        i = head.end()
        while i < n and depth > 0:
            if sql[i] == "(":
                depth += 1
            elif sql[i] == ")":
                depth -= 1
            i += 1
        if depth != 0:
            # Unbalanced parens (shouldn't happen for valid SQL) -- bail out
            # rather than guess, so callers fall back to "no CTE prefix found".
            return "", sql
        pos = i
    return sql[:pos], sql[pos:]


def build_neighbor_sql(
    primary_sql: str,
    allowed_tables: Iterable[str] | None = None,
    insight_columns_by_table: dict[str, list[str]] | None = None,
    limit: int = 25,
) -> str | None:
    if not primary_sql or not primary_sql.strip():
        return None
    scan_sql = _strip_sql_comments(primary_sql)
    cte_names = _extract_cte_names(primary_sql)
    cte_prefix, outer_sql = _split_cte_prefix(scan_sql)
    allowed_variants: set[str] = set()
    if allowed_tables:
        for table in allowed_tables:
            allowed_variants.update(_table_name_variants(table))

    # Scan only the OUTER query for the base table and WHERE clause -- not the
    # full text -- so a CTE's own (usually differently-scoped) FROM/WHERE is
    # never mistaken for the primary query's actual filter scope.
    base_table: str | None = None
    base_variants: set[str] = set()
    base_alias: str | None = None
    for match in TABLE_REF_RE.finditer(outer_sql):
        ref = match.group(1).strip()
        if not ref or ref.startswith("("):
            continue
        normalized = _normalize_table_token(ref)
        ref_base = normalized.split(".")[-1]
        if normalized in cte_names or ref_base in cte_names:
            continue
        variants = _table_name_variants(ref)
        if allowed_variants and not (variants & allowed_variants):
            continue
        base_table = ref
        base_variants = variants
        # The outer query may alias this table ("FROM t AS T" / "FROM t T") and
        # then qualify WHERE-clause columns with that alias ("T.EMAILID = ...").
        # Preserve it so the standalone neighbor query still resolves those
        # qualified references instead of erroring with "invalid identifier".
        alias_match = _TABLE_ALIAS_RE.match(outer_sql, match.end())
        if alias_match and alias_match.group(1).lower() not in _ALIAS_BLOCKING_WORDS:
            base_alias = alias_match.group(1)
        break
    if not base_table:
        return None

    where_clause = _extract_first_where(outer_sql)
    if not where_clause:
        return None

    projection = "*"
    if insight_columns_by_table:
        cols: list[str] = []
        for variant in base_variants:
            hit = insight_columns_by_table.get(variant)
            if hit:
                cols = hit
                break
        if cols:
            projection = ", ".join(_quote_ident(col) for col in cols)

    from_clause = f"{base_table} AS {base_alias}" if base_alias else base_table
    neighbor_select = f"SELECT {projection} FROM {from_clause} WHERE {where_clause} LIMIT {limit}"
    if cte_prefix:
        # Preserve the original CTEs verbatim so any CTE reference inside the
        # outer WHERE clause (e.g. "CALENDERYEAR = (SELECT MAX(...) FROM SomeCte)")
        # still resolves when this query runs standalone.
        return f"{cte_prefix} {neighbor_select}"
    return neighbor_select
