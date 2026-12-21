from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from concurrent.futures import Future, ThreadPoolExecutor
import logging
import json
import hashlib
import math
import re
import time
from typing import Any, Dict, List, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from .analytics.pricing.book import KIND_PROFILE_REFRESH
from .analytics.tracker import bind_to_current_step, track_node
from .config import Settings
from .history import SQLHistoryStore
from .forecasting import ForecastEngine
from .filter_value_resolver import FILTER_KEY_TO_COLUMN, FilterAmbiguity, FilterMatch, FilterValueResolver, _normalize_for_match
from .llm import DirectGenAIChat, get_fast_llm, get_pro_llm
from .sqlite_history import SQLiteHistoryStore
from .user_profile import UserProfileStore, build_profile_signals
from .models import ChartOption, ChartOptions, ChartSelection, FollowUpSuggestions, IntentResult, SQLGenerationResult
from .prompts import (
    ANSWER_PROMPT,
    CHART_SELECTION_PROMPT,
    CLARIFY_PROMPT,
    FORECAST_ANSWER_PROMPT,
    FOLLOW_UP_PROMPT,
    FOLLOWUP_SUGGESTIONS_PROMPT,
    INTENT_PROMPT,
    NON_DATA_PROMPT,
    RECOMMENDATION_ANSWER_PROMPT,
    REFINE_PROMPT,
    SQL_PROMPT,
    SQL_REPAIR_PROMPT,
    USER_PROFILE_PROMPT,
)
from .schema_loader import build_compact_schema_context, build_insight_columns_map, load_schema_from_file
from .snowflake_client import SnowflakeClient
from .utils import extract_json
from .validators import apply_limit, build_neighbor_sql, validate_sql
from .validators import validate_forecast_sql_contract
from .vector_store import retrieve_examples_from_qdrant


logger = logging.getLogger(__name__)
FORECAST_KEYWORDS_RE = re.compile(
    r"\b(forecast|predict|prediction|projection|next\s+year|next\s+\d+\s+years?)\b",
    re.IGNORECASE,
)
# A reply to a clarification question that declines to pick a specific value and instead
# asks the system to just proceed (e.g. the eval harness's standard "Use all available data
# and reasonable defaults"). When detected, filter-value ambiguity checks should pick their
# best-guess candidate instead of asking again -- see best_effort_filters in GraphState and
# its use in resolve_hierarchy_filters / generate_sql / repair_sql.
BEST_EFFORT_REPLY_RE = re.compile(
    r"\b(use\s+(?:all\s+)?(?:available\s+)?(?:data\s+)?(?:and\s+)?reasonable\s+defaults?"
    r"|use\s+your\s+best\s+(?:guess|judgm?ent)"
    r"|(?:just\s+)?pick\s+(?:one|any|whichever)"
    r"|doesn'?t\s+matter(?:\s+which)?"
    r"|any\s+(?:one\s+)?is\s+fine"
    r"|use\s+whatever\s+(?:fits|works|is\s+closest)"
    r"|(?:just\s+)?proceed\s+(?:with\s+)?(?:your\s+)?best\s+(?:guess|effort))\b",
    re.IGNORECASE,
)


def _previous_turn_was_clarification(item: Any) -> bool:
    """True when the session's latest stored turn asked the user something instead of
    answering: clarify turns store the bot's question as the answer with no SQL and no
    rows (see store_history_node). Used to scope best-effort handling to genuine replies
    to a clarification, so a fresh question that happens to say e.g. "doesn't matter
    which" is never treated as permission to auto-pick filter values."""
    if item is None:
        return False
    return bool((item.answer or "").strip()) and not (item.sql or "").strip() and not item.rows_sample
RECOMMENDATION_KEYWORDS_RE = re.compile(
    # recommend\w* also covers "recommends"/"recommendation(s)"/"recommending" -
    # \brecommendation\b alone never matched the plural "recommendations" since
    # there is no word boundary before the trailing "s".
    r"\b(recommend\w*|focus(?:\s+area)?|action(?:s)?)\b",
    re.IGNORECASE,
)
# "opportunity"/"opportunities" alone is too weak a signal - it also appears in
# ordinary analytical questions about a dimension ("Which BU performance spikes
# indicate opportunity for rapid scaling?"), which forced those into the
# company-recommendation flow ("Include the company name...") even though the
# question named a dimension (BU/SBU/GTM/...), not a specific partner. Only
# treat it as a recommendation signal when the question is not itself a
# generic "which/what <dimension>" analytical question.
_RECOMMENDATION_OPPORTUNITY_RE = re.compile(r"\bopportunit(?:y|ies)\b", re.IGNORECASE)
_GENERIC_DIMENSION_QUESTION_RE = re.compile(
    r"^\s*(?:which|what)\s+(?:bu|sbu|gtm|sub[\s-]?gtm|category|categories|brand|brands|"
    r"product(?:\s+group)?s?|customer|customers|partner|partners)\b",
    re.IGNORECASE,
)
# The hardcoded recommendation SQL builder (_build_company_recommendation_sql) only ever
# ranks product/customer revenue combinations - it has no notion of working capital, DSO,
# payables, inventory, credit, or margin. "recommend"/"action(s)"/"focus" are broad enough
# that questions about those other concepts (e.g. "Recommend optimal credit limits
# considering receivable aging", "What actions could reduce NWC while supporting growth?")
# were being forced into that same generic product/customer template regardless of what
# they actually asked about. When one of these concepts is named, skip the hardcoded
# recommendation flow and let normal SQL generation (which knows how to route to the right
# table per the schema) handle it instead.
_NON_PRODUCT_METRIC_RE = re.compile(
    r"\b(nwc|working\s*capital|dso|days\s+sales\s+outstanding|receivables?|accounts?\s+receivable|"
    r"\bar\b|overdue|collections?|aging|payables?|accounts?\s+payable|\bap\b|credit|"
    r"inventory|\bstock\b|\bdio\b|days\s+inventory|cash|ebitda|margins?|backlog|"
    r"open\s+orders?|purchase\s+orders?|pricing|prices?|cross[\s-]?sell\w*|bundle\w*|"
    r"upsell\w*|quote\w*|turnaround|orchestrat\w*|lead\s+times?)\b",
    re.IGNORECASE,
)
RECOMMENDATION_DEFAULT_YEARS = 3
RECOMMENDATION_MAX_YEARS = 10
NEIGHBOR_LIMIT = 15
NEIGHBOR_TIMEOUT_SECS = 8.0
# Rows shown to the chart selector: enough to judge shape and magnitude
# without paying for the whole result.
CHART_SAMPLE_ROWS = 12
_neighbor_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="neighbor")
# Off-request-path pool for rebuilding user profiles, so it never adds latency.
_profile_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="profile")


class GraphState(TypedDict, total=False):
    session_id: str
    question: str
    user_email: str | None
    company_name: str | None
    intent: str
    followup_action: str | None
    # Question with pronouns/ellipsis resolved against session history. Used for
    # example retrieval and SQL generation; `question` stays as the user typed it.
    resolved_question: str
    clarification_question: str | None
    restricted_category: str | None
    schema_context: str
    example_context: str
    sql: str
    sql_assumptions: str | None
    sql_valid: bool
    sql_error: str | None
    sql_repair_attempted: bool
    # Repairs run so far this turn; sql_repair_attempted flips to True once it reaches
    # SQL_REPAIR_MAX_ATTEMPTS, which is what the routes check.
    sql_repair_count: int
    # Set instead of sql when generate_sql/repair_sql determine the question's
    # concept has no schema match. Routes straight to clarify (see
    # route_after_sql_generation) instead of hitting validate_sql/execute_sql.
    no_data_reason: str | None
    # True once recommendation_fallback_sql has run for this turn. Prevents route_validation/
    # route_after_execute from looping back into it a second time.
    recommendation_fallback_attempted: bool
    limited_sql: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    row_count: int
    too_many_rows: bool
    # Wider row slice used only by the insight step (see insight_fetch_rows).
    rows_insight: List[Dict[str, Any]]
    overflowed_insight: bool
    result_summary: str
    answer: str
    chart_options: Dict[str, Any]
    followup_questions: List[str]
    error: str | None
    from_history: bool
    is_forecast: bool
    forecast_metric: str
    forecast_horizon_years: int
    recommendation_years: int
    hierarchy_filters: Dict[str, str]
    filter_ambiguities: List[Dict[str, Any]]
    # True when this turn's question is a generic "use reasonable defaults / don't ask
    # again" reply (see BEST_EFFORT_REPLY_RE). Filter-ambiguity checks in
    # resolve_hierarchy_filters and generate_sql/repair_sql use this to pick their best
    # guess instead of raising another clarification question.
    best_effort_filters: bool
    breakdown_column: str | None
    forecast_result: Dict[str, Any]
    forecast_contract: Dict[str, Any]
    _neighbor_future: Any
    _debug_neighbor_payload: str
    _debug_insight_payload: str


def _truncate(value: str | None, limit: int) -> str:
    if not value:
        return ""
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _preview(value: str | None, limit: int = 320) -> str:
    return _truncate(value, limit).replace("\n", "\\n")


_REPORTING_TONE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:on|upon) evaluating(?: the (?:data|results|output|rows))?,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\bwhile checking(?: the (?:data|results|output|rows))?,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\bafter reviewing(?: the (?:data|results|output|rows))?,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\bbased on my analysis,?\s*", re.IGNORECASE), ""),
    (re.compile(r"\bi (?:checked|found|looked at|reviewed|analyzed|analysed)(?: that)?\s*", re.IGNORECASE), ""),
)

_ANSWER_COLUMN_LABELS: dict[str, str] = {
    "ACTUAL_SALES": "actual sales",
    "BACKENDS_INCOME": "backend income",
    "BUSINESSBRAND": "brand",
    "BUSINESSLINE": "business line",
    "CATEGORY": "category",
    "COUNTRYNAME": "country",
    "CUSTOMERGROUPNAME": "customer group",
    "CUSTOMERNAME": "customer",
    "CUSTOMERSEGMENT": "customer segment",
    "GROSSMARGIN": "gross margin",
    "GROSSMARGIN_FP": "gross margin",
    "GTM_DESC": "route-to-market",
    "INVENTORY_WRITEOFF": "inventory write-off",
    "MAIN_CLUSTER": "main region",
    "MISBUSINESSUNIT": "business unit",
    "NETSALES_FP": "revenue",
    "NETSALES_RETURN_FP": "sales returns",
    "NET_STOCK_PROVISION": "stock provisions",
    "ORDER_TYPE": "order type",
    "PAYMENTTYPE": "payment type",
    "PRICE_REBATES": "price rebates",
    "PRODUCT": "product",
    "PRODUCTGROUP": "product group",
    "PROVISION_COGS": "cost provisions",
    "REGION_CLUSTER": "region",
    "SALES_PROMOTION": "sales promotion",
    "SUBGTM_DESC": "sub route-to-market",
    "TRANSACTIONMARGIN": "transaction margin",
}

_ANSWER_TABLE_LABELS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:HEXA_DEV\.)?VW_GENAI_GROSSMARGIN_SUMMARY\b", re.IGNORECASE), "gross margin summary"),
    (re.compile(r"\b(?:HEXA_DEV\.)?VW_GENAI_REVENUE_SUMMARY\b", re.IGNORECASE), "revenue summary"),
    (re.compile(r"\b(?:HEXA_DEV\.)?VW_GENAI_[A-Z0-9_]+(?:_SUMMARY|_TABLE)?\b", re.IGNORECASE), "the source data"),
)

_ANSWER_COLUMN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(column) for column in sorted(_ANSWER_COLUMN_LABELS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_ANSWER_RAW_IDENTIFIER_PATTERN = re.compile(r"`?\b([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b`?")


def _replace_answer_column_labels(content: str) -> str:
    cleaned = content
    for pattern, label in _ANSWER_TABLE_LABELS:
        cleaned = pattern.sub(label, cleaned)

    def _replace(match: re.Match[str]) -> str:
        return _ANSWER_COLUMN_LABELS.get(match.group(1).upper(), match.group(0))

    cleaned = _ANSWER_COLUMN_PATTERN.sub(_replace, cleaned)

    def _replace_raw_identifier(match: re.Match[str]) -> str:
        raw = match.group(1).upper()
        label = _ANSWER_COLUMN_LABELS.get(raw)
        if label:
            return label
        label = raw.lower().replace("_", " ")
        label = re.sub(r"\bfp\b", "", label).strip()
        label = re.sub(r"\s+", " ", label)
        return label

    return _ANSWER_RAW_IDENTIFIER_PATTERN.sub(_replace_raw_identifier, cleaned)


def _enforce_reporting_tone(content: str) -> str:
    cleaned = content
    for pattern, replacement in _REPORTING_TONE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = _replace_answer_column_labels(cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        match = re.match(r"^(?P<prefix>(?:[-*]\s+|\d+\.\s+)?)(?P<body>.*)$", line)
        if match:
            prefix = match.group("prefix")
            body = match.group("body")
            if body and body[0].islower():
                body = body[0].upper() + body[1:]
            line = f"{prefix}{body}"
        lines.append(line)
    return "\n".join(lines).strip()


def _with_timing(
    state: GraphState,
    timing_key: str,
    started_at: float,
    payload: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    elapsed = max(0.0, time.perf_counter() - started_at)
    _ = state
    logger.info("Timing: %s=%.3fs", timing_key, elapsed)
    return dict(payload or {})


def _extract_prompt_references(example_context: str) -> list[tuple[str, str]]:
    if not example_context.strip():
        return []
    refs: list[tuple[str, str]] = []
    blocks = [block.strip() for block in example_context.split("\n\n") if block.strip()]
    for block in blocks:
        question = ""
        sql = ""
        for line in block.splitlines():
            text = line.strip()
            if text.lower().startswith("question:"):
                question = text.split(":", 1)[1].strip()
            elif text.lower().startswith("sql:"):
                sql = text.split(":", 1)[1].strip()
        if question or sql:
            refs.append((question, sql))
    return refs


def _log_prompt_references(example_context: str) -> None:
    refs = _extract_prompt_references(example_context)
    if not refs:
        logger.info("Prompt references: none")
        return
    logger.info("Prompt references selected: count=%d", len(refs))
    for idx, (question, sql) in enumerate(refs, start=1):
        logger.info(
            "Prompt reference %d: question=%s sql=%s",
            idx,
            _preview(question, 220),
            _preview(sql, 320),
        )


def _coerce_message_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=True)
    except Exception:
        return str(value)


def _format_messages_for_log(messages: list[Any]) -> str:
    formatted: list[str] = []
    for idx, msg in enumerate(messages, start=1):
        role = getattr(msg, "type", None) or getattr(msg, "role", None) or msg.__class__.__name__
        content = _coerce_message_content(getattr(msg, "content", msg))
        formatted.append(f"[{idx}] role={role}\n{content}")
    return "\n\n".join(formatted)


def _normalize_assumptions(value: str | list[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        cleaned = [item.strip() for item in value if item and item.strip()]
        return " ".join(cleaned) if cleaned else None
    if isinstance(value, str):
        return value.strip() or None
    return None


def _coerce_filter_value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return " | ".join(parts)
    if isinstance(value, dict):
        parts = [str(item).strip() for item in value.values() if str(item).strip()]
        return " | ".join(parts)
    return str(value).strip()


def _coerce_hierarchy_filters_payload(raw_filters: Any) -> Dict[str, str]:
    if not isinstance(raw_filters, dict):
        return {}
    normalized: Dict[str, str] = {}
    for key, raw_value in raw_filters.items():
        key_text = str(key).strip()
        if not key_text:
            continue
        value_text = _coerce_filter_value_text(raw_value)
        if not value_text:
            continue
        normalized[key_text] = value_text
    return normalized


def _looks_like_forecast_question(question: str | None) -> bool:
    if not question:
        return False
    return bool(FORECAST_KEYWORDS_RE.search(question))


# INTENT_PROMPT explicitly forbids needs_clarification for a missing/partial time period
# (the SQL step is instructed to default to the most recent available period instead), but
# the classifier LLM occasionally asks anyway -- most visibly on a follow-up turn, right
# after the user has already answered one clarification (e.g. "which metric?"), producing a
# second clarification round ("which year or period?") that stalls the conversation instead
# of ever generating SQL. This is a deterministic backstop for that non-compliance: any
# clarification question that is ONLY about a time period gets downgraded back to a normal
# query so SQL generation applies its own default-period assumption instead of re-prompting.
_TIME_PERIOD_ONLY_CLARIFICATION_RE = re.compile(
    r"^[^.?]*\b(?:year|period|quarter|month|time\s*frame|timeframe|date\s*range)\b[^.?]*\?\s*$",
    re.IGNORECASE,
)


def _is_time_period_only_clarification(clarification: str | None) -> bool:
    if not clarification:
        return False
    text = clarification.strip()
    if "\n" in text or len(text) > 160:
        return False
    return bool(_TIME_PERIOD_ONLY_CLARIFICATION_RE.match(text))


def _looks_like_recommendation_question(question: str | None) -> bool:
    if not question:
        return False
    text = question.strip()
    if RECOMMENDATION_KEYWORDS_RE.search(text):
        return True
    if _RECOMMENDATION_OPPORTUNITY_RE.search(text) and not _GENERIC_DIMENSION_QUESTION_RE.match(text):
        return True
    return False


# --- Guardrails: sensitive / backend requests ------------------------------------
# Requests for personal/contact information (PII) must be declined outright.
_SENSITIVE_INFO_RE = re.compile(
    r"\b(?:"
    r"e[-\s]?mail(?:\s*(?:address(?:es)?|id))?"
    r"|phone(?:\s*(?:numbers?|nos?))?|mobile\s*(?:numbers?|nos?)|telephone|whatsapp"
    r"|contact\s*(?:numbers?|nos?|details?|info(?:rmation)?)"
    r"|(?:physical|postal|mailing|home|residential|shipping|billing|street|delivery|office)\s*address(?:es)?"
    r"|address(?:es)?\s+(?:of|for)\b"
    r"|personal\s*(?:details?|info(?:rmation)?|data)"
    r"|pii|passport|national\s*id|emirates\s*id|bank\s*account|iban|credit\s*card"
    r"|date\s*of\s*birth|\bdob\b|\bssn\b|social\s*security"
    r")\b",
    re.IGNORECASE,
)

# Requests about backend implementation, database schema, or table/column structure
# must be declined. Narrowly scoped so ordinary analytics phrasing is not caught
# (e.g. "backend income" is a real metric, so plain "backend" excludes it).
_SCHEMA_BACKEND_RE = re.compile(
    r"(?:"
    r"\bschema\b"
    r"|\bddl\b"
    r"|\bdata\s*model\b"
    r"|(?:table|column|field|database|db)\s+(?:structure|definition|layout|design|schema)"
    r"|(?:structure|definition|layout|design)\s+of\s+(?:the\s+)?[\w\s\"']*\b(?:table|database|view|column)s?\b"
    r"|database\s+(?:structure|design|layout|tables?|schema)"
    r"|(?:list|show|give|name|display)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?(?:available\s+)?(?:tables?|columns?|fields?)\b"
    r"|(?:what|which|how\s+many)\s+(?:are\s+the\s+)?(?:tables?|columns?|fields?)\b"
    r"|(?:tables?|columns?|fields?)\s+(?:names?|list)\b"
    r"|(?:column|field)\s+names?\b"
    r"|primary\s+key|foreign\s+key"
    r"|back[\s-]?end\s+(?:implementation|code|system|logic|server|api|architecture|design|details?)"
    r"|\bback[\s-]?ends?\b(?!\s*income)"
    r"|underlying\s+(?:table|database|data|schema|structure|store)"
    r"|how\s+(?:is|are)\s+.*?\b(?:stored|structured|modell?ed)\b"
    r"|how\s+(?:does|do|is|are)\s+(?:the\s+)?(?:backend|database|system|data\s+pipeline)\b"
    r"|what\s+(?:database|db|tables?|columns?)\s+(?:do|does|are|is)\b"
    r")",
    re.IGNORECASE,
)

_RESTRICTED_MESSAGES: dict[str, str] = {
    "sensitive": (
        "I'm sorry, but I can't help with that. I'm not able to share sensitive or personal "
        "information such as customer contact details, email addresses, phone numbers, or "
        "physical addresses. I can help with aggregated business metrics and analytics instead."
    ),
    "schema_backend": (
        "I'm sorry, but I can't share backend implementation details, database schema, or "
        "table/column structure. I can help answer business questions using the available data instead."
    ),
}


def _restricted_message(category: str | None) -> str:
    return _RESTRICTED_MESSAGES.get(category or "", _RESTRICTED_MESSAGES["schema_backend"])


def _detect_restricted_request(question: str | None) -> str | None:
    """Return the restricted category for a question, or None if it is allowed.

    Deterministic backstop for the intent classifier so sensitive/backend requests
    are declined reliably (not left to the LLM). Sensitive PII is checked first.
    """
    text = (question or "").strip()
    if not text:
        return None
    if _SENSITIVE_INFO_RE.search(text):
        return "sensitive"
    if _SCHEMA_BACKEND_RE.search(text):
        return "schema_backend"
    return None


def _is_effectively_empty_result(rows: list[dict[str, Any]]) -> bool:
    """True when there's nothing to report on, not just when `rows` is empty.

    A bare aggregate (SUM/COUNT with no GROUP BY) over a WHERE clause that matches
    nothing doesn't return zero rows - SQL returns one row with the aggregate as
    NULL. That row is truthy, so a plain `not rows` check misses it and the full
    insight prompt runs anyway, inventing Key Insights/Deep Insight/Business
    Impact/Recommendations about a null value. Treat a single row of all-null
    values the same as no rows at all.
    """
    if not rows:
        return True
    if len(rows) == 1 and all(value is None for value in rows[0].values()):
        return True
    return False


def _ensure_desc_order_nulls_last(sql: str) -> str:
    if not sql or not re.search(r"\border\s+by\b", sql, flags=re.IGNORECASE):
        return sql

    def _replace(match: re.Match[str]) -> str:
        expr = match.group("expr")
        suffix = match.group("suffix") or ""
        return f"{expr} DESC NULLS LAST{suffix}"

    return re.sub(
        r"(?P<expr>(?:\"[^\"]+\"|[A-Za-z_][A-Za-z0-9_.$]*|\d+))\s+DESC(?!\s+NULLS\s+(?:FIRST|LAST))(?P<suffix>\s*(?:,|\n|$))",
        _replace,
        sql,
        flags=re.IGNORECASE,
    )


def _sql_prompt_hierarchy_filters(state: GraphState, mode: str) -> str:
    """Hierarchy filters as handed to the data_query SQL prompt.

    In "llm" mode the model picks the filter columns itself from the question and
    the literal values it writes are corrected afterwards by
    canonicalize_sql_filter_literals, so pre-extracted filters are withheld to stop
    a regex column guess overriding the model. Forecast and recommendation keep
    them: those paths build SQL from the structured filters, not from the model.
    """
    filters = state.get("hierarchy_filters") or {}
    intent = str(state.get("intent") or "").strip().lower()
    if str(mode or "").strip().lower() == "llm" and intent not in {"forecast", "recommendation"}:
        return "{}"
    return json.dumps(filters, ensure_ascii=True)


def _canonicalize_sql_with_filter_values(
    sql: str,
    assumptions: str | None,
    filter_resolver: FilterValueResolver,
    question: str | None = None,
    allow_ambiguity: bool = True,
) -> tuple[str, str | None, list[FilterAmbiguity]]:
    try:
        canonical_sql, matches, ambiguities = filter_resolver.canonicalize_sql_filter_literals(
            sql, question, allow_ambiguity=allow_ambiguity
        )
    except Exception as exc:
        logger.warning("SQL filter literal canonicalization skipped: %s", exc)
        return _ensure_desc_order_nulls_last(sql), assumptions, []
    canonical_sql = _ensure_desc_order_nulls_last(canonical_sql)
    if not matches:
        return canonical_sql, assumptions, ambiguities
    notes = [
        f"{item.column} '{item.input_value}' resolved to '{item.matched_value}'"
        for item in matches
    ]
    logger.info("SQL filter literal canonicalization: %s", "; ".join(notes))
    note_text = " ".join(notes)
    if assumptions:
        return canonical_sql, f"{assumptions} {note_text}", ambiguities
    return canonical_sql, note_text, ambiguities


def _canonicalize_forecast_country_in_literals(
    sql: str,
    hierarchy_filters: Dict[str, str],
    filter_resolver: FilterValueResolver,
) -> tuple[str, list[str]]:
    if not sql:
        return sql, []
    country_values = _split_filter_values((hierarchy_filters or {}).get("country"))
    if not country_values:
        return sql, []

    notes: list[str] = []
    pattern = re.compile(
        r"(?P<prefix>(?:UPPER\(\s*)?(?:\b[A-Za-z_][A-Za-z0-9_]*\.)?\"?COUNTRYNAME\"?(?:\s*\))?\s+IN\s*\()(?P<body>[^)]*)(?P<suffix>\))",
        flags=re.IGNORECASE,
    )

    def _replace_item(match: re.Match[str]) -> str:
        raw_sql_value = match.group("value")
        raw_value = raw_sql_value.replace("''", "'").strip()
        resolved = filter_resolver.resolve_literal("COUNTRYNAME", raw_value)
        if resolved is None or resolved.matched_value == raw_value:
            return match.group(0)
        note = f"COUNTRYNAME '{resolved.input_value}' resolved to '{resolved.matched_value}'"
        if note not in notes:
            notes.append(note)
        escaped = resolved.matched_value.replace("'", "''")
        return f"'{escaped}'"

    def _replace_in_clause(match: re.Match[str]) -> str:
        body = match.group("body")
        replaced_body = re.sub(
            r"'(?P<value>(?:''|[^'])*)'",
            _replace_item,
            body,
        )
        return f"{match.group('prefix')}{replaced_body}{match.group('suffix')}"

    return pattern.sub(_replace_in_clause, sql), notes


def _uppercase_business_filter_sql_literals(sql: str) -> str:
    if not sql:
        return sql
    filter_columns = (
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
        "COMPANYNAME",
    )
    columns_pattern = "|".join(re.escape(column) for column in filter_columns)

    def _replace_simple(match: re.Match[str]) -> str:
        return f"{match.group('prefix')}'{match.group('value').upper()}'"

    sql = re.sub(
        rf"(?P<prefix>\b(?:{columns_pattern})\b\s+(?:=|ILIKE|LIKE)\s*)'(?P<value>(?:''|[^'])*)'",
        _replace_simple,
        sql,
        flags=re.IGNORECASE,
    )

    def _replace_in(match: re.Match[str]) -> str:
        values = re.sub(
            r"'(?P<value>(?:''|[^'])*)'",
            lambda item: f"'{item.group('value').upper()}'",
            match.group("values"),
        )
        return f"{match.group('prefix')}({values})"

    return re.sub(
        rf"(?P<prefix>\b(?:{columns_pattern})\b\s+IN\s*)\((?P<values>[^)]*)\)",
        _replace_in,
        sql,
        flags=re.IGNORECASE,
    )


def _filter_ambiguity_payload(ambiguities: list[FilterAmbiguity]) -> list[dict[str, Any]]:
    return [
        {
            "key": item.key,
            "column": item.column,
            "input_value": item.input_value,
            "options": [
                {
                    "matched_value": option.matched_value,
                    "confidence": option.confidence,
                }
                for option in item.options
            ],
        }
        for item in ambiguities
    ]


def _format_filter_ambiguity_question(ambiguities: list[dict[str, Any]]) -> str:
    # Two distinct situations share the FilterAmbiguity shape:
    #  - a genuine tie: several real values are all plausible matches (confidence
    #    at or above the match threshold) -- ask which one was meant.
    #  - no real match at all: filter_value_resolver's unresolvable-literal check
    #    (confidence 0.0 by construction, see UNRESOLVED_SUGGESTION_LIMIT) -- the
    #    listed values are the closest real ones, not candidates that matched.
    # Conflating the two produced "I found multiple possible matches" for a value
    # that matched nothing at all, which reads as though the system already
    # confirmed the term means something in this data when it hasn't.
    tie_parts: list[str] = []
    unresolved_parts: list[str] = []
    for item in ambiguities:
        label = str(item.get("key") or item.get("column") or "filter")
        raw_value = str(item.get("input_value") or "").strip()
        raw_options = item.get("options") or []
        options = [
            str(option.get("matched_value") or "").strip()
            for option in raw_options
            if str(option.get("matched_value") or "").strip()
        ]
        if not options:
            continue
        options_text = ", ".join(f"'{option}'" for option in options)
        is_unresolved = all(float(option.get("confidence") or 0.0) <= 0.0 for option in raw_options)
        if is_unresolved:
            unresolved_parts.append(f"{label} '{raw_value}' (closest real values: {options_text})")
        else:
            tie_parts.append(f"{label} '{raw_value}': {options_text}")
    if not tie_parts and not unresolved_parts:
        return "I found multiple possible matches for a filter value. Please choose the exact value to use."
    sentences = []
    if unresolved_parts:
        sentences.append(f"I couldn't find {'; '.join(unresolved_parts)} in the data. Could you confirm the exact value, or rephrase?")
    if tie_parts:
        sentences.append(f"I found multiple possible matches. Please choose the exact value for: {'; '.join(tie_parts)}.")
    return " ".join(sentences)


def _extract_year_window_from_question(question: str | None, default_years: int = RECOMMENDATION_DEFAULT_YEARS) -> int:
    text = (question or "").strip().lower()
    if not text:
        return default_years

    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    patterns = [
        r"\b(?:last|past|previous|recent)\s+(\d+)\s+(?:financial\s+)?years?\b",
        r"\b(?:last|past|previous|recent)\s+(\d+)\s+yrs?\b",
        r"\bfor\s+(\d+)\s+(?:financial\s+)?years?\b",
        r"\bacross\s+(\d+)\s+(?:financial\s+)?years?\b",
        r"\b(?:last|past|previous|recent)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:financial\s+)?years?\b",
        r"\b(?:last|past|previous|recent)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\s+yrs?\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1).strip().lower()
        if raw.isdigit():
            value = int(raw)
        else:
            value = number_words.get(raw, default_years)
        return max(1, min(RECOMMENDATION_MAX_YEARS, value))
    return default_years


def _escape_sql_literal(value: str) -> str:
    return value.replace("'", "''")


def _tokenize_identifier(value: str | None) -> set[str]:
    text = str(value or "").strip().lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return {token for token in text.split() if token}


def _is_numeric_schema_type(type_name: str | None) -> bool:
    text = (type_name or "").strip().upper()
    if not text:
        return False
    return any(token in text for token in ("NUMBER", "NUMERIC", "DECIMAL", "FLOAT", "DOUBLE", "INT", "REAL"))


def _pick_best_column_by_tokens(
    columns: set[str],
    include_tokens: set[str],
    fallback_contains: set[str] | None = None,
) -> str | None:
    if not columns:
        return None
    ranked: list[tuple[int, int, str]] = []
    for col in columns:
        col_tokens = _tokenize_identifier(col)
        overlap = len(col_tokens & include_tokens)
        contains_bonus = 0
        if fallback_contains and any(token in col.lower() for token in fallback_contains):
            contains_bonus = 1
        ranked.append((overlap, contains_bonus, col))
    ranked.sort(key=lambda item: (item[0], item[1], -len(item[2])), reverse=True)
    top = ranked[0]
    if top[0] <= 0 and top[1] <= 0:
        return None
    return top[2]


def _select_time_columns(column_map: dict[str, dict[str, Any]]) -> tuple[str | None, str | None, str | None]:
    columns = set(column_map.keys())
    year_col = _pick_best_column_by_tokens(columns, {"financial", "year"}, {"year"})
    month_col = _pick_best_column_by_tokens(columns, {"month", "no"}, {"month"})
    email_col = _pick_best_column_by_tokens(columns, {"email", "id"}, {"email"})
    return year_col, month_col, email_col


def _select_filter_columns(column_map: dict[str, dict[str, Any]]) -> dict[str, str]:
    columns = set(column_map.keys())
    filter_tokens: dict[str, set[str]] = {
        "category": {"category"},
        "gtm": {"gtm", "desc"},
        "subgtm": {"subgtm", "desc"},
        "customer": {"customer", "name"},
        "sbu": {"sbu"},
        "bu": {"business", "unit", "bu"},
        "brand": {"brand"},
        "cluster": {"cluster", "region"},
        "country": {"country"},
        "company": {"company"},
        "productgroup": {"product", "group"},
        "product": {"product"},
    }
    selected: dict[str, str] = {}
    for key, tokens in filter_tokens.items():
        col = _pick_best_column_by_tokens(columns, tokens, tokens)
        if col:
            selected[key] = col
    return selected


def _select_metric_column(column_map: dict[str, dict[str, Any]], metric_hint: str) -> str | None:
    metric_tokens = _tokenize_identifier(metric_hint)
    columns = set(column_map.keys())
    numeric_cols = {
        name
        for name, meta in column_map.items()
        if _is_numeric_schema_type(meta.get("type"))
    }
    if not numeric_cols:
        return None

    banned_tokens = {"year", "month", "rank", "days", "no"}
    scored: list[tuple[int, int, str]] = []
    for col in numeric_cols:
        tokens = _tokenize_identifier(col)
        overlap = len(tokens & metric_tokens) if metric_tokens else 0
        penalty = len(tokens & banned_tokens)
        scored.append((overlap, -penalty, col))
    scored.sort(key=lambda item: (item[0], item[1], -len(item[2])), reverse=True)
    if scored and scored[0][0] > 0:
        return scored[0][2]

    safe_numeric = [
        col for _, _, col in scored
        if not (_tokenize_identifier(col) & banned_tokens)
    ]
    return safe_numeric[0] if safe_numeric else scored[0][2]


def _build_schema_forecast_plan(
    schema_tables: list[dict[str, Any]],
    metric: str,
    hierarchy_filters: Dict[str, str],
    breakdown_column: str | None,
) -> dict[str, Any]:
    default_policy = {
        "model_candidates": [],
        "seasonal_period": 12,
        "min_train_points": 6,
        "sarimax_min_train_points": 18,
        "xgboost_min_train_points": 18,
        "sarimax_dynamic_driver_limit": 3,
        "xgboost_max_lag": 12,
        "fetch_limit_multiplier": 50,
        "fetch_limit_floor": 5000,
        "max_groups": 25,
        "confidence_level": 80,
        "rank_tie_mae_pct": 0.02,
        "xgboost_params": {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
        },
    }
    ranked: list[tuple[int, dict[str, Any]]] = []
    for table in schema_tables:
        table_name = (table.get("table") or table.get("name") or "").strip()
        if not table_name:
            continue
        columns = table.get("columns") or []
        column_map: dict[str, dict[str, Any]] = {
            (str(col.get("name") or "").strip().upper()): col
            for col in columns
            if str(col.get("name") or "").strip()
        }
        if not column_map:
            continue

        year_col, month_col, email_col = _select_time_columns(column_map)
        if not year_col or not month_col or not email_col:
            continue

        metric_col = _select_metric_column(column_map, metric)
        if metric_col is None:
            continue

        active_filter_columns = _select_filter_columns(column_map)
        filter_score = 0
        for key in active_filter_columns:
            raw_value = (hierarchy_filters or {}).get(key)
            if not _is_generic_filter_value(raw_value):
                filter_score += 8

        breakdown_ok = not breakdown_column or breakdown_column.upper() in column_map
        if breakdown_column and not breakdown_ok:
            continue

        excluded_driver_cols = {
            metric_col,
            year_col,
            month_col,
            email_col,
            *active_filter_columns.values(),
        }
        numeric_driver_extra = [
            name
            for name, meta in column_map.items()
            if _is_numeric_schema_type(meta.get("type"))
            and name not in excluded_driver_cols
        ]
        driver_candidates = numeric_driver_extra[:8]

        metric_tokens = _tokenize_identifier(metric)
        metric_overlap = len(_tokenize_identifier(metric_col) & metric_tokens) if metric_tokens else 0

        score = 0
        score += 50 + (metric_overlap * 30)
        score += filter_score
        score += len(driver_candidates)

        ranked.append(
            (
                score,
                {
                    "table": table_name,
                    "metric_col": metric_col,
                    "year_col": year_col,
                    "month_col": month_col,
                    "email_col": email_col,
                    "filter_map": active_filter_columns,
                    "driver_cols": driver_candidates,
                    "available_columns": list(column_map.keys()),
                    "breakdown_column": breakdown_column.upper() if breakdown_column else None,
                    "policy": dict(default_policy),
                },
            )
        )

    if not ranked:
        return {
            "table": "",
            "metric_col": "",
            "year_col": "",
            "month_col": "",
            "email_col": "",
            "filter_map": {},
            "driver_cols": [],
            "available_columns": [],
            "breakdown_column": breakdown_column,
            "policy": dict(default_policy),
        }

    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[0][1]


def _schema_columns_index(schema_tables: list[dict[str, Any]]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for table in schema_tables:
        table_name = (table.get("table") or table.get("name") or "").strip()
        if not table_name:
            continue
        cols = {
            str(col.get("name") or "").strip().upper()
            for col in (table.get("columns") or [])
            if str(col.get("name") or "").strip()
        }
        if cols:
            index[table_name.upper()] = cols
    return index


def _normalize_forecast_plan(
    candidate: dict[str, Any] | None,
    schema_tables: list[dict[str, Any]],
    metric: str,
    hierarchy_filters: Dict[str, str],
    breakdown_column: str | None,
) -> dict[str, Any]:
    if not isinstance(candidate, dict):
        return _build_schema_forecast_plan(schema_tables, metric, hierarchy_filters, breakdown_column)

    table = str(candidate.get("table") or "").strip()
    metric_col = str(candidate.get("metric_column") or "").strip().upper()
    year_col = str(candidate.get("year_column") or "").strip().upper()
    month_col = str(candidate.get("month_column") or "").strip().upper()
    email_col = str(candidate.get("email_column") or "").strip().upper()
    driver_cols = [
        str(item).strip().upper()
        for item in (candidate.get("driver_columns") or [])
        if str(item).strip()
    ]
    filter_map_raw = candidate.get("filter_columns") or {}
    filter_map = {
        str(k).strip().lower(): str(v).strip().upper()
        for k, v in filter_map_raw.items()
        if str(k).strip() and str(v).strip()
    } if isinstance(filter_map_raw, dict) else {}
    selected_breakdown = str(candidate.get("breakdown_column") or "").strip().upper() or None
    policy_raw = candidate.get("policy") if isinstance(candidate.get("policy"), dict) else {}

    allowed_models = {
        "exponential_smoothing",
        "arima",
        "sarimax",
        "xgboost",
        "auto_arima",
        "auto_ets",
        "auto_theta",
    }
    model_candidates = []
    for item in (policy_raw.get("model_candidates") or []):
        text = str(item).strip().lower()
        if text in allowed_models and text not in model_candidates:
            model_candidates.append(text)
    if len(model_candidates) > 7:
        model_candidates = model_candidates[:7]

    def _as_int(name: str, default: int, min_v: int, max_v: int) -> int:
        try:
            value = int(policy_raw.get(name, default))
        except Exception:
            value = default
        return max(min_v, min(max_v, value))

    def _as_float(name: str, default: float, min_v: float, max_v: float) -> float:
        try:
            value = float(policy_raw.get(name, default))
        except Exception:
            value = default
        return max(min_v, min(max_v, value))

    xgb_raw = policy_raw.get("xgboost_params") if isinstance(policy_raw.get("xgboost_params"), dict) else {}
    xgb_params = {
        "n_estimators": _as_int("n_estimators", 300, 50, 1000),
        "max_depth": _as_int("max_depth", 4, 2, 12),
        "learning_rate": _as_float("learning_rate", 0.05, 0.005, 0.4),
        "subsample": _as_float("subsample", 0.9, 0.5, 1.0),
        "colsample_bytree": _as_float("colsample_bytree", 0.9, 0.5, 1.0),
    }
    if xgb_raw:
        try:
            xgb_params["n_estimators"] = max(50, min(1000, int(xgb_raw.get("n_estimators", xgb_params["n_estimators"]))))
        except Exception:
            pass
        try:
            xgb_params["max_depth"] = max(2, min(12, int(xgb_raw.get("max_depth", xgb_params["max_depth"]))))
        except Exception:
            pass
        try:
            xgb_params["learning_rate"] = max(0.005, min(0.4, float(xgb_raw.get("learning_rate", xgb_params["learning_rate"]))))
        except Exception:
            pass
        try:
            xgb_params["subsample"] = max(0.5, min(1.0, float(xgb_raw.get("subsample", xgb_params["subsample"]))))
        except Exception:
            pass
        try:
            xgb_params["colsample_bytree"] = max(0.5, min(1.0, float(xgb_raw.get("colsample_bytree", xgb_params["colsample_bytree"]))))
        except Exception:
            pass

    policy = {
        "model_candidates": model_candidates,
        "seasonal_period": _as_int("seasonal_period", 12, 1, 24),
        "min_train_points": _as_int("min_train_points", 6, 3, 72),
        "sarimax_min_train_points": _as_int("sarimax_min_train_points", 18, 12, 96),
        "xgboost_min_train_points": _as_int("xgboost_min_train_points", 18, 12, 120),
        "sarimax_dynamic_driver_limit": _as_int("sarimax_dynamic_driver_limit", 3, 1, 12),
        "xgboost_max_lag": _as_int("xgboost_max_lag", 12, 3, 24),
        "fetch_limit_multiplier": _as_int("fetch_limit_multiplier", 50, 2, 500),
        "fetch_limit_floor": _as_int("fetch_limit_floor", 5000, 500, 200000),
        "max_groups": _as_int("max_groups", 25, 1, 200),
        "confidence_level": _as_int("confidence_level", 80, 70, 99),
        "rank_tie_mae_pct": _as_float("rank_tie_mae_pct", 0.02, 0.0, 0.5),
        "xgboost_params": xgb_params,
    }

    by_table = _schema_columns_index(schema_tables)
    table_cols = by_table.get(table.upper())
    if not table or not table_cols:
        return _build_schema_forecast_plan(schema_tables, metric, hierarchy_filters, breakdown_column)
    if not all(col in table_cols for col in (metric_col, year_col, month_col, email_col)):
        return _build_schema_forecast_plan(schema_tables, metric, hierarchy_filters, breakdown_column)

    cleaned_driver_cols = [col for col in driver_cols if col in table_cols and col != metric_col]
    cleaned_filter_map = {
        key: col
        for key, col in filter_map.items()
        if col in table_cols
        and key in {
            "category",
            "gtm",
            "subgtm",
            "customer",
            "sbu",
            "bu",
            "brand",
            "cluster",
            "country",
            "company",
            "productgroup",
            "product",
        }
    }

    final_breakdown = (breakdown_column or selected_breakdown or "").strip().upper() or None
    if final_breakdown and final_breakdown not in table_cols:
        final_breakdown = None

    return {
        "table": table,
        "metric_col": metric_col,
        "year_col": year_col,
        "month_col": month_col,
        "email_col": email_col,
        "filter_map": cleaned_filter_map,
        "driver_cols": cleaned_driver_cols,
        "available_columns": list(table_cols),
        "breakdown_column": final_breakdown,
        "policy": policy,
    }


def _is_generic_filter_value(value: str | None) -> bool:
    if value is None:
        return True
    text = str(value).strip().lower()
    if not text:
        return True
    return text in {
        "all",
        "overall",
        "total",
        "global",
        "any",
        "all countries",
        "all country",
        "all sbu",
        "all bu",
        "all brand",
        "all cluster",
        "all company",
        "all companies",
    }


def _split_filter_values(raw_value: str | None) -> list[str]:
    if raw_value is None:
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    normalized = re.sub(r"\s*(?:,|&|\band\b)\s*", "|", text, flags=re.IGNORECASE)
    parts = [part.strip() for part in normalized.split("|") if part.strip()]
    unique: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = part.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(part)
    return unique


def _looks_like_dimension_phrase(candidate: str) -> bool:
    text = candidate.strip().lower()
    if not text:
        return True
    normalized = re.sub(r"\b(and|&)\b", " ", text)
    tokens = [t for t in re.split(r"\s+", normalized) if t]
    if not tokens:
        return True
    allowed = {
        "country",
        "countries",
        "cluster",
        "clusters",
        "brand",
        "brands",
        "company",
        "companies",
        "customer",
        "customers",
        "category",
        "categories",
        "gtm",
        "subgtm",
        "product",
        "products",
        "group",
        "sbu",
        "bu",
        "business",
        "unit",
        "misbusinessunit",
    }
    return all(token in allowed for token in tokens)


def _clean_filter_candidate(candidate: str) -> str:
    cleaned = candidate.strip(" .,'\"")
    cleaned = re.sub(r"\s+\b(revenue|sales|forecast|prediction|projection|amount|value)\b\s*$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:and|&)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" .,'\"")


# Words that are never a filter value on their own. Without this guard the
# label-then-value patterns capture the preposition that follows the label:
# "revenue for msg sbu for FY 2025" yielded SBU = 'for'.
_STOPWORD_FILTER_VALUES = {
    "a", "an", "the", "for", "in", "of", "on", "at", "to", "by", "and", "or",
    "with", "from", "as", "is", "are", "was", "were", "be", "this", "that",
    "these", "those", "my", "our", "their", "its", "it", "we", "us",
    "show", "give", "list", "get", "please", "me", "what", "which",
    "top", "bottom", "best", "worst", "highest", "lowest", "total",
    "revenue", "sales", "margin", "profit", "value", "amount", "data", "report",
    # analytic phrasing that reads as a value but never is one
    "wise", "trend", "trends", "growth", "performance", "breakdown", "split",
    "contribution", "analysis", "summary", "comparison", "distribution",
    # time granularities: "by SBU and month" is a grouping list, not SBU='month'
    "month", "months", "quarter", "quarters", "year", "years", "week", "weeks",
    "day", "days", "date", "dates", "period", "periods", "mtd", "ytd", "qtd",
    # comparative/reflexive words: "brands outperform others within the same
    # category" names no specific value -- it's asking to compare ACROSS every
    # value of the dimension, not filter to one. Without these, phrases like
    # "others within the same" were captured verbatim and fuzzy-resolved to a
    # real (but wrong) database value, silently collapsing an all-values
    # comparison down to a single arbitrary one.
    "others", "other", "same", "another", "each", "every", "any", "all",
    "different", "various", "within", "across", "between", "among",
}


def _is_stopword_filter_value(candidate: str | None) -> bool:
    text = str(candidate or "").strip().lower().strip(" .,'\"")
    if not text:
        return True
    tokens = [token for token in re.split(r"\s+", text) if token]
    return all(token in _STOPWORD_FILTER_VALUES for token in tokens)


def _strip_leading_stopwords(candidate: str | None) -> str:
    tokens = [token for token in re.split(r"\s+", str(candidate or "").strip()) if token]
    while tokens and tokens[0].lower().strip(" .,'\"") in _STOPWORD_FILTER_VALUES:
        tokens.pop(0)
    return " ".join(tokens)


# Label written AFTER the value ("msg sbu", "HP brand", "east africa cluster").
# The patterns in _extract_hierarchy_filters_from_question only match the
# label-then-value order, so this word order needs its own pass.
_LABEL_SUFFIX_ALIASES: tuple[tuple[str, str], ...] = (
    ("productgroup", r"product\s+group"),
    ("subgtm", r"sub\s*gtm(?:[_\s]desc)?"),
    ("gtm", r"gtm(?:[_\s]desc)?"),
    ("category", r"category"),
    ("customer", r"customer(?:name)?"),
    ("brand", r"brand"),
    ("country", r"country"),
    ("cluster", r"(?:cluster|region)"),
    ("sbu", r"sbu"),
    ("bu", r"(?:business\s+unit|misbusinessunit)"),
    ("company", r"company"),
    ("product", r"product"),
)

# A more specific label already consumed the value, so skip the broader one.
_LABEL_SUFFIX_CONFLICTS = {"product": ("productgroup",), "gtm": ("subgtm",)}

# When the label is preceded by one of these the phrase is a breakdown or a
# label-then-value construction, not a value: "revenue trend by sbu" groups by
# SBU, it does not filter on "trend".
_LABEL_SUFFIX_BLOCKING_TAIL = {
    "by", "per", "across", "wise", "each", "every", "and", "or",
    "for", "in", "of", "to", "with", "from", "at", "on", "the", "a", "an",
}


def _looks_like_non_geo_phrase(candidate: str) -> bool:
    text = candidate.strip().lower()
    return bool(
        re.match(r"^(?:category|brand|product(?:\s+group)?|customer|company|country|region|cluster|gtm|subgtm|sbu|bu)\b", text)
        or _looks_like_time_filter_value(text)
    )


def _looks_like_time_filter_value(candidate: str | None) -> bool:
    text = str(candidate or "").strip().lower()
    if not text:
        return False
    text = re.sub(r"^(?:for|in|within|of)\s+", "", text)
    text = re.sub(r"^(?:the|a|an)\s+", "", text)
    number_words = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    period_units = r"(?:financial|fiscal|calendar)?\s*(?:years?|months?|quarters?|qtrs?)"
    quarter_number = r"(?:[1-4]|one|two|three|four)"
    quarter_unit = rf"(?:q(?:uarter)?|qtr)s?"
    calendar_quarter = rf"(?:{quarter_unit}\s*{quarter_number}|quarter\s*{quarter_number})"
    fiscal_quarter = rf"(?:fq[1-4]|financial\s+quarter\s*{quarter_number}|fiscal\s+quarter\s*{quarter_number})"
    quarter_period = rf"(?:{calendar_quarter}|{fiscal_quarter})"
    relative_period = rf"(?:last|past|previous|prior|next)\s+(?:(?:\d+|{number_words})\s+)?{period_units}"
    current_period = rf"(?:current|this|latest|most\s+recent)\s+{period_units}"
    fy_period = r"(?:fy|financial\s+year|fiscal\s+year|calendar\s+year)\s*\d{2,4}"
    return bool(
        re.fullmatch(relative_period, text)
        or re.fullmatch(current_period, text)
        or re.fullmatch(fy_period, text)
        or re.fullmatch(rf"(?:current|this|latest|most\s+recent|last|previous|prior)\s+year", text)
        or re.fullmatch(quarter_period, text)
        or re.fullmatch(rf"{quarter_period}\s+\d{{2,4}}", text)
        # A bare year ("2025") or year range ("2023-2025") is a time filter, not
        # a dimension value; without this "Show revenue for 2025" inferred
        # country = '2025'.
        or re.fullmatch(r"(?:19|20)\d{2}", text)
        or re.fullmatch(r"(?:19|20)\d{2}\s*(?:-|to|and)\s*(?:19|20)?\d{2}", text)
    )


def _contains_clause_boundary(candidate: str | None) -> bool:
    text = str(candidate or "").strip().lower()
    return bool(
        re.search(
            r"\b(?:which|what|show|give|list|made|generated|contributing|contribute|highest|largest|most|top|latest|current|forecast|predict|next|last|previous|financial|fiscal"
            # Verbs/adjectives from analytical question phrasing ("SBU has
            # the strongest growth trend", "GTM perform across ...") that a
            # label-suffix regex can otherwise mistake for a dimension value
            # because they follow the label word directly.
            r"|has|have|having|does|do|is|are|was|were"
            r"|perform|performs|performing|performance"
            r"|outperform|outperforms|underperform|underperforms"
            r"|strongest|weakest|stronger|weaker|strong|weak"
            r"|trend|trends|accelerat\w*|decelerat\w*"
            r"|indicate|indicates|indicating|signal|signals|signaling)\b",
            text,
        )
    )


_REGION_ALIAS_VALUES = {
    "KSA",
}

_COUNTRY_BREAKDOWN_CLUSTER_ALIASES = {
    "KSA",
    "SAUDI",
    "SAUDI ARABIA",
}

_CANONICAL_FILTER_VALUES = {
    "cluster": {
        "KSA": "SAUDI",
        "SAUDI": "SAUDI",
        "SAUDI ARABIA": "SAUDI",
    },
    "country": {
        "KSA": "SAUDI ARABIA",
        "SAUDI": "SAUDI ARABIA",
        "SAUDI ARABIA": "SAUDI ARABIA",
        "UAE": "UTD.ARAB EMIR.",
        "UNITED ARAB EMIRATES": "UTD.ARAB EMIR.",
        "UTD.ARAB EMIR": "UTD.ARAB EMIR.",
        "UTD.ARAB EMIR.": "UTD.ARAB EMIR.",
    },
}

# Geo terms recognized immediately adjacent to a dimension label in the
# composite "<geo> <dimension>" pattern (e.g. "KSA SBU"). Kept as a literal
# alternation (rather than derived from _CANONICAL_FILTER_VALUES) since it
# must be a valid regex fragment and only needs the phrasings users actually
# type, not every canonical DB spelling.
_GEO_ALIAS_PATTERN = r"KSA|SAUDI(?:\s+ARABIA)?|UAE|UNITED\s+ARAB\s+EMIRATES"


def _normalize_filter_value(key: str, candidate: str) -> str:
    normalized = candidate.strip()
    if not normalized:
        return normalized
    canonical = _CANONICAL_FILTER_VALUES.get(key, {})
    return canonical.get(normalized.upper(), normalized)


def _is_region_alias(value: str) -> bool:
    return value.upper().strip() in _REGION_ALIAS_VALUES


def _asks_for_country_breakdown(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(
        re.search(r"\b(?:countries|country\s+contribut(?:ion|ing)|by\s+country|top\s+countries)\b", text)
    )


def _should_treat_country_filter_as_cluster(question: str | None, value: str | None) -> bool:
    if not _asks_for_country_breakdown(question):
        return False
    value_text = str(value or "").strip()
    if not value_text:
        return False
    normalized = value_text.upper()
    return normalized in _COUNTRY_BREAKDOWN_CLUSTER_ALIASES or normalized in _CANONICAL_FILTER_VALUES["cluster"]


def _extract_country_breakdown_cluster(question: str | None) -> str:
    if not _asks_for_country_breakdown(question):
        return ""
    text = (question or "").strip()
    match = re.search(
        r"\b(?:for|in|within)\s+([A-Za-z][A-Za-z .-]{1,40}?)(?=\s*,|\s+(?:show|which|what|countries|country)\b)",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    candidate = _clean_filter_candidate(match.group(1))
    if not _should_treat_country_filter_as_cluster(question, candidate):
        return ""
    return _normalize_filter_value("cluster", candidate)


def _extract_implicit_geo_filter(question: str, extracted: Dict[str, str]) -> Dict[str, str]:
    # Any explicit dimension already resolved means the trailing phrase is not
    # an unlabelled geography; inferring a country on top of it invented
    # filters like country = 'HP brand for FY2025'.
    if any(extracted.values()):
        return extracted

    matches = list(re.finditer(
        r"\b(?:in|within|of|for)\s+(.+?)(?=\s+and\s+indicate\b|\s+and\s+whether\b|[?.!]?$|$)",
        question,
        flags=re.IGNORECASE,
    ))
    if not matches:
        return extracted

    candidate = _clean_filter_candidate(_strip_leading_stopwords(matches[-1].group(1)))
    if _contains_clause_boundary(candidate):
        return extracted
    if re.search(r"\b(?:current|financial|fiscal)\s+year\b", candidate, flags=re.IGNORECASE):
        trailing_geo = re.search(r"\bfor\s+([A-Za-z][A-Za-z .-]{1,40})$", candidate, flags=re.IGNORECASE)
        if not trailing_geo:
            return extracted
        candidate = _clean_filter_candidate(_strip_leading_stopwords(trailing_geo.group(1)))
    if re.search(r"\b(?:business\s+unit|misbusinessunit|sbu|bu)\b", candidate, flags=re.IGNORECASE):
        return extracted
    if _looks_like_non_geo_phrase(candidate):
        return extracted
    if not candidate or _is_generic_filter_value(candidate) or _looks_like_dimension_phrase(candidate):
        return extracted

    normalized = candidate.upper().strip()
    if normalized in _REGION_ALIAS_VALUES:
        extracted["cluster"] = _normalize_filter_value("cluster", candidate)
    elif not _is_region_alias(candidate):
        extracted["country"] = _normalize_filter_value("country", candidate)
    return extracted


def _extract_hierarchy_filters_from_question(question: str | None) -> Dict[str, str]:
    text = (question or "").strip()
    if not text:
        return {}

    patterns = {
        "category": [r"\bcategory\s+(.+?)(?=(?:\s+(?:revenue|sales|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "gtm": [r"\bgtm(?:_desc|\s+desc)?\s+(.+?)(?=(?:\s+(?:revenue|sales|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "subgtm": [r"\bsub\s*gtm(?:_desc|\s+desc)?\s+(.+?)(?=(?:\s+(?:revenue|sales|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "customer": [
            r"\b(?:customer|customername)\s+(?:is\s+called|is\s+named|is|called|named)\s+(.+?)(?=(?:\s+(?:show|revenue|sales|by|next|fy|with|across|over)\b|\s*,|$))",
            r"\b(?:customer|customername)\s+(.+?)(?=(?:\s+(?:show|revenue|sales|by|next|fy|with|across|over)\b|\s*,|$))",
        ],
        "brand": [r"\bbrand\s+(.+?)(?=(?:\s+(?:revenue|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "country": [r"\bcountry\s+(.+?)(?=(?:\s+(?:revenue|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "cluster": [r"\b(?:cluster|region)\s+(.+?)(?=(?:\s+(?:revenue|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "sbu": [r"\bsbu\s+(.+?)(?=(?:\s+(?:revenue|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "bu": [r"\b(?:bu|business\s+unit|misbusinessunit)\s+(.+?)(?=(?:\s+(?:revenue|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "company": [r"\bcompany\s+(.+?)(?=(?:\s+(?:revenue|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "productgroup": [r"\bproduct\s+group\s+(.+?)(?=(?:\s+(?:revenue|sales|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
        "product": [r"\bproduct\s+(.+?)(?=(?:\s+(?:revenue|sales|for|in|by|next|fy|with|across|over|and)\b|\s*,|$))"],
    }

    extracted: Dict[str, str] = {}
    for key, regexes in patterns.items():
        for regex in regexes:
            match = re.search(regex, text, flags=re.IGNORECASE)
            if not match:
                continue
            candidate = _clean_filter_candidate(_strip_leading_stopwords(match.group(1)))
            if (
                not _is_generic_filter_value(candidate)
                and not _is_stopword_filter_value(candidate)
                and not _looks_like_dimension_phrase(candidate)
                and not _looks_like_time_filter_value(candidate)
                and not _contains_clause_boundary(candidate)
            ):
                if key == "country" and _is_region_alias(candidate):
                    break
                extracted[key] = _normalize_filter_value(key, candidate)
            break

    # Second pass for the value-before-label order ("msg sbu"). Capture up to
    # four preceding tokens, then drop the leading filler so "total revenue for
    # msg sbu" resolves to "msg" rather than the whole phrase.
    for key, alias in _LABEL_SUFFIX_ALIASES:
        if extracted.get(key):
            continue
        if any(extracted.get(other) for other in _LABEL_SUFFIX_CONFLICTS.get(key, ())):
            continue
        # Composite "<geo> <dimension>" phrasing (e.g. "KSA SBU", "Categories
        # ... within KSA SBU") means filter on the geography, group by the
        # dimension. Check for the geo word immediately adjacent to the
        # dimension label FIRST — before the generic up-to-4-token capture
        # below, which would otherwise swallow unrelated leading words (e.g.
        # "untapped potential within KSA" for "... within KSA SBU") and never
        # reduce to the bare geo term.
        if key != "country":
            # Trailing s? so plural phrasing ("KSA SBUs", "KSA GTMs") is
            # recognized too, not just the singular label.
            geo_suffix = re.search(rf"\b({_GEO_ALIAS_PATTERN})\s+{alias}s?\b", text, flags=re.IGNORECASE)
            if geo_suffix:
                if not extracted.get("country") and not extracted.get("cluster"):
                    extracted["country"] = _normalize_filter_value("country", geo_suffix.group(1))
                continue
        match = re.search(
            rf"\b([A-Za-z0-9][\w&./-]*(?:\s+[A-Za-z0-9][\w&./-]*){{0,3}})\s+{alias}\b",
            text,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        phrase_tokens = [token for token in re.split(r"\s+", match.group(1).strip()) if token]
        if phrase_tokens and phrase_tokens[-1].lower() in _LABEL_SUFFIX_BLOCKING_TAIL:
            continue
        candidate = _clean_filter_candidate(_strip_leading_stopwords(match.group(1)))
        if (
            not candidate
            or _is_generic_filter_value(candidate)
            or _is_stopword_filter_value(candidate)
            or _looks_like_dimension_phrase(candidate)
            or _looks_like_time_filter_value(candidate)
            or _contains_clause_boundary(candidate)
        ):
            continue
        if _is_region_alias(candidate):
            # Composite "<geo> <dimension>" phrasing (e.g. "KSA SBU", "KSA
            # Category") means: filter on the geography, group by the
            # dimension — the geo word itself is never a value of that
            # dimension. Route it into the country filter instead of
            # mis-extracting e.g. sbu = 'KSA' (which fails to match any real
            # SBU and forces a bogus clarification question).
            if key != "country" and not extracted.get("country") and not extracted.get("cluster"):
                extracted["country"] = _normalize_filter_value("country", candidate)
            continue
        extracted[key] = _normalize_filter_value(key, candidate)

    country_breakdown_cluster = _extract_country_breakdown_cluster(text)
    if country_breakdown_cluster and not extracted.get("cluster") and not extracted.get("country"):
        extracted["cluster"] = country_breakdown_cluster
    return _extract_implicit_geo_filter(text, extracted)


def _looks_like_filter_correction(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(
        re.search(
            r"\b(?:the\s+)?(?:customer|customername|brand|company|sbu|bu|business\s+unit|product|product\s+group|category|country|region|cluster)\s+"
            r"(?:is\s+called|is\s+named|is|called|named)\b|\bfilter\s+by\b|\buse\s+(?:customer|brand|company|sbu|bu|product|category|country|region|cluster)\b",
            text,
        )
    )


def _mentions_customer_dimension(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(re.search(r"\b(?:customer|customername)\b", text))


def _mentions_region_dimension(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(re.search(r"\b(?:region|cluster)\b", text))


def _mentions_country_dimension(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(re.search(r"\bcountry\b", text))


def _mentions_category_dimension(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(re.search(r"\bcategory\b", text))


def _mentions_productgroup_dimension(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(re.search(r"\bproduct\s+group\b", text))


def _mentions_product_dimension(question: str | None) -> bool:
    text = (question or "").strip().lower()
    if not text:
        return False
    return bool(re.search(r"\bproducts?\b", text)) and not _mentions_productgroup_dimension(text)


def _forecast_geo_scope_preference(question: str | None) -> str:
    has_region = _mentions_region_dimension(question)
    has_country = _mentions_country_dimension(question)
    if has_region and not has_country:
        return "region"
    if has_country and not has_region:
        return "country"
    return ""


def _forecast_geo_scope_clarification_question(value: str = "this value") -> str:
    return f"For this forecast context, should {value} be treated as Region Cluster or Country?"


def _is_forecast_geo_scope_clarification_answer(answer: str | None) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return False
    return (
        "forecast context" in text
        and "region cluster" in text
        and "country" in text
    )


def _has_implicit_geo_phrase(question: str | None) -> bool:
    text = (question or "").strip()
    if not text or _mentions_region_dimension(text) or _mentions_country_dimension(text):
        return False
    candidate = _extract_last_geo_token(text)
    return bool(candidate and not _is_generic_filter_value(candidate) and not _looks_like_dimension_phrase(candidate) and not _looks_like_non_geo_phrase(candidate))


def _forecast_geo_scope_choice(question: str | None) -> str:
    text = (question or "").strip().lower()
    if not text:
        return ""
    if re.search(r"\b(?:region|cluster)\b", text):
        return "region"
    if re.search(r"\bcountry\b", text):
        return "country"
    return ""


def _extract_last_geo_token(question: str | None) -> str:
    text = (question or "").strip()
    if not text:
        return ""
    matches = list(re.finditer(r"\b(?:in|for|within|of|and)\s+([A-Za-z][A-Za-z .-]{1,40})(?=\s+(?:revenue|sales|forecast|for|in|next|fy|financial)\b|[?.!]?$|$)", text, flags=re.IGNORECASE))
    if not matches:
        return ""
    return _clean_filter_candidate(matches[-1].group(1))


def _should_attempt_forecast_customer_brand_remap(
    *,
    intent: str | None,
    question: str | None,
    filters: Dict[str, str],
    resolved: Dict[str, str],
    ambiguities: list[Any],
) -> bool:
    if not ambiguities:
        return False
    if (intent or "").strip().lower() != "forecast":
        return False
    if _mentions_customer_dimension(question):
        return False
    if (filters.get("brand") or "").strip() or (resolved.get("brand") or "").strip():
        return False
    return True


def _should_prefer_cluster_over_country_for_forecast(
    *,
    intent: str | None,
    question: str | None,
    filters: Dict[str, str],
) -> bool:
    if (intent or "").strip().lower() != "forecast":
        return False
    if not (filters.get("cluster") and filters.get("country")):
        return False
    if not _mentions_region_dimension(question):
        return False
    if _mentions_country_dimension(question):
        return False
    return True


def _try_remap_unqualified_forecast_taxonomy_to_category(
    *,
    intent: str | None,
    question: str | None,
    filters: Dict[str, str],
    resolved: Dict[str, str],
    filter_resolver: FilterValueResolver,
) -> Dict[str, str] | None:
    if (intent or "").strip().lower() != "forecast":
        return None
    if _mentions_category_dimension(question) or _mentions_productgroup_dimension(question) or _mentions_product_dimension(question):
        return None
    if (filters.get("category") or "").strip() or (resolved.get("category") or "").strip():
        return None
    raw_value = str(filters.get("productgroup") or filters.get("product") or "").strip()
    if not raw_value:
        return None
    try:
        category_resolved, category_matches, category_ambiguities = filter_resolver.resolve_filters_with_ambiguity(
            {"category": raw_value}
        )
    except Exception as exc:
        logger.warning("Forecast taxonomy->category remap check failed: %s", exc)
        return None
    if not category_resolved.get("category") or not category_matches or category_ambiguities:
        return None
    merged = dict(filters)
    merged.pop("product", None)
    merged.pop("productgroup", None)
    merged.update(resolved)
    merged.pop("product", None)
    merged.pop("productgroup", None)
    merged["category"] = str(category_resolved["category"])
    logger.info(
        "Filter: remapped unqualified forecast taxonomy='%s' to category='%s'",
        raw_value,
        merged["category"],
    )
    return merged


# Values the question-text regex pulls out (e.g. "the product lifecycle?" -> product "lifecycle?")
# are weaker evidence than LLM-extracted filters, so a match on raw character similarity alone is
# not enough: "lifecycle?" -> 'LIFE STYLE' scored 0.737, above filter_match_min_confidence, and
# forced a filter the user never asked for. Such values must match exactly, by containment or a
# shared token, via an alias, or with at least this fuzzy score. Checked offline against all 708
# eval questions: only that one false match is affected.
QUESTION_TEXT_FILTER_MIN_FUZZY_SCORE = 0.86

# A single fast-model repair left compile errors (GROUP BY on a SELECT alias, window-function
# misuse, single-row subqueries) unfixed often enough that users saw raw Snowflake errors, so a
# second attempt is allowed, made with the stronger SQL model.
SQL_REPAIR_MAX_ATTEMPTS = 2
SQL_ERROR_USER_MESSAGE = (
    "I couldn't build a working query for this question. Please try rephrasing it, or narrow it "
    "down (for example to a specific period, product group or partner)."
)


def _is_weak_question_text_match(match: FilterMatch, question_text_filters: Dict[str, str]) -> bool:
    if match.source != "value_list":
        return False
    raw = question_text_filters.get(match.key)
    if raw is None or _normalize_for_match(raw) != _normalize_for_match(match.input_value):
        return False
    left = _normalize_for_match(match.input_value)
    right = _normalize_for_match(match.matched_value)
    if not left or not right or left in right or right in left or set(left.split()) & set(right.split()):
        return False
    return match.confidence < QUESTION_TEXT_FILTER_MIN_FUZZY_SCORE


def _merge_hierarchy_filters(llm_filters: Dict[str, str], question: str | None) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    for key, value in (llm_filters or {}).items():
        value_text = str(value).strip()
        if _is_generic_filter_value(value_text):
            continue
        if _looks_like_time_filter_value(value_text):
            logger.info("Filter: ignored %s='%s' because it looks like a time range", key, value_text)
            continue
        if _is_stopword_filter_value(value_text):
            logger.info("Filter: ignored %s='%s' because it is filler, not a value", key, value_text)
            continue
        if _contains_clause_boundary(value_text):
            logger.info("Filter: ignored %s='%s' because it looks like a clause, not a value", key, value_text)
            continue
        if key == "country" and _should_treat_country_filter_as_cluster(question, value_text):
            merged["cluster"] = _normalize_filter_value("cluster", value_text)
            continue
        if key == "country" and _is_region_alias(value_text):
            continue
        if key == "country" and re.search(r"\b(?:business\s+unit|misbusinessunit|sbu|bu)\b", value_text, flags=re.IGNORECASE):
            continue
        merged[key] = _normalize_filter_value(key, value_text)

    question_filters = _extract_hierarchy_filters_from_question(question)
    for key, value in question_filters.items():
        if key == "country" and _should_treat_country_filter_as_cluster(question, value):
            if "cluster" not in merged or _is_generic_filter_value(merged.get("cluster")):
                merged["cluster"] = _normalize_filter_value("cluster", value)
            continue
        if key not in merged or _is_generic_filter_value(merged.get(key)):
            merged[key] = value
    if merged.get("bu") and merged.get("country"):
        country = str(merged["country"]).casefold()
        bu = str(merged["bu"]).casefold()
        if "business unit" in country or country == bu or bu in country:
            merged.pop("country", None)
    return merged


def _infer_breakdown_column(question: str | None) -> str | None:
    text = (question or "").lower()
    if re.search(r"\bby\s+cluster\s*(?:,|and)\s*country\b|\bby\s+country\s*(?:,|and)\s*cluster\b", text):
        return "COUNTRYNAME"
    if "by country" in text:
        return "COUNTRYNAME"
    if "by cluster" in text:
        return "REGION_CLUSTER"
    if "by brand" in text:
        return "BUSINESSBRAND"
    if "by bu" in text or "by misbusinessunit" in text:
        return "MISBUSINESSUNIT"
    if "by sbu" in text:
        return "SBU"
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _aggregate_rows(rows: list[dict], columns: list[str], edge_rows: int) -> dict[str, Any]:
    """Describe a result set that is too large to send verbatim.

    Truncating to the first N rows is worse than lossy - it is misleading, because
    the model then reports the extremes of the *slice* as the extremes of the data.
    So compute the real totals and the real min/max (carrying the label columns that
    identify them) and send those alongside the head and tail rows.
    """
    label_cols = [c for c in columns if not all(_is_number(r.get(c)) for r in rows if c in r)]
    numeric_cols = [c for c in columns if c not in label_cols]

    def _label_for(row: dict) -> dict[str, Any]:
        return {c: row.get(c) for c in label_cols} or {"row": rows.index(row)}

    stats: dict[str, Any] = {}
    for col in numeric_cols:
        vals = [(r.get(col), r) for r in rows if _is_number(r.get(col))]
        if not vals:
            continue
        lo = min(vals, key=lambda p: p[0])
        hi = max(vals, key=lambda p: p[0])
        total = sum(v for v, _ in vals)
        stats[col] = {
            "total": total,
            "average": total / len(vals),
            "min": {"value": lo[0], "at": _label_for(lo[1])},
            "max": {"value": hi[0], "at": _label_for(hi[1])},
            "counted": len(vals),
        }
    return {
        "note": (
            "The full result was too large to include verbatim. These aggregates are "
            "computed over EVERY row, so totals and min/max are exact - use them for any "
            "claim about highest, lowest, or totals. The sample rows below are only the "
            "first and last rows by the query's own ordering."
        ),
        "total_rows": len(rows),
        "columns": columns,
        "aggregates_over_all_rows": stats,
        "first_rows": rows[:edge_rows],
        "last_rows": rows[-edge_rows:] if len(rows) > edge_rows else [],
    }


def _build_insight_payload(
    rows: list[dict],
    columns: list[str],
    char_budget: int,
    edge_rows: int,
) -> tuple[str, bool]:
    """Serialize rows for the insight prompt, aggregating only if over budget.

    Returns (payload_json, was_aggregated).
    """
    if not rows:
        return "[]", False
    full = json.dumps(rows, ensure_ascii=True, default=str)
    if len(full) <= char_budget:
        # Always carry the exact row count alongside the rows, even when sent
        # verbatim - without it the model has to count array entries itself
        # to answer "how many", and has been observed inventing a plausible
        # round number (e.g. reporting 2,000 when 70 rows were returned)
        # instead of counting correctly.
        envelope = json.dumps(
            {"total_rows": len(rows), "rows": rows},
            ensure_ascii=True,
            default=str,
        )
        return envelope, False
    payload = json.dumps(
        _aggregate_rows(rows, columns or list(rows[0].keys()), edge_rows),
        ensure_ascii=True,
        default=str,
    )
    return payload, True


def _can_summarize_large_result(question: str | None, sql: str | None) -> bool:
    text = (question or "").strip().lower()
    sql_text = (sql or "").strip().lower()
    if not text or not sql_text:
        return False
    if not re.search(r"\bgroup\s+by\b|\border\s+by\b", sql_text):
        return False
    return bool(
        re.search(
            r"\b(?:which|show|how\s+does|how\s+do|by|across|highest|largest|top|underperforming|declining|growth|trend|perform)\b",
            text,
        )
    )


def _build_forecast_training_sql(
    schema_tables: list[dict[str, Any]],
    user_email: str,
    metric: str,
    hierarchy_filters: Dict[str, str],
    breakdown_column: str | None,
    forecast_plan: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    if forecast_plan:
        plan = _normalize_forecast_plan(
            forecast_plan,
            schema_tables,
            metric,
            hierarchy_filters,
            breakdown_column,
        )
    else:
        plan = _build_schema_forecast_plan(schema_tables, metric, hierarchy_filters, breakdown_column)
    table = str(plan.get("table") or "").strip()
    metric_col = str(plan.get("metric_col") or "").strip()
    year_col = str(plan.get("year_col") or "").strip()
    month_col = str(plan.get("month_col") or "").strip()
    email_col = str(plan.get("email_col") or "").strip()

    if not table or not metric_col or not year_col or not month_col or not email_col:
        raise ValueError("Forecast planner could not determine required source columns from schema")
    filter_map = dict(plan.get("filter_map") or {})
    driver_cols = [str(item) for item in (plan.get("driver_cols") or []) if str(item).strip()]
    breakdown_selected = plan.get("breakdown_column")
    available_columns = {str(item).upper() for item in (plan.get("available_columns") or [])}

    def _build_where(include_keys: set[str] | None = None) -> str:
        email_text = (user_email or "").strip()
        where_parts: list[str] = []
        if email_text:
            escaped_email = _escape_sql_literal(email_text)
            where_parts.append(f"{email_col} ILIKE '{escaped_email}'")
        else:
            where_parts.append(f"{email_col} IS NOT NULL")

        active_keys = include_keys or set(filter_map.keys())
        for key, col in filter_map.items():
            if key not in active_keys:
                continue
            raw_value = (hierarchy_filters or {}).get(key)
            if _is_generic_filter_value(raw_value):
                continue
            values = _split_filter_values(raw_value)
            if not values:
                continue
            if len(values) == 1:
                where_parts.append(f"{col} ILIKE '{_escape_sql_literal(values[0])}'")
                continue
            or_parts = [f"{col} ILIKE '{_escape_sql_literal(item)}'" for item in values]
            where_parts.append("(" + " OR ".join(or_parts) + ")")
        return " AND ".join(where_parts)

    where_clause = _build_where()
    completed_year_where_clause = _build_where(include_keys={"sbu", "bu", "brand", "company"})
    select_breakdown = f"src.{breakdown_selected},\n    " if breakdown_selected else ""
    group_breakdown = f"src.{breakdown_selected}, " if breakdown_selected else ""
    order_breakdown = f"src.{breakdown_selected}, " if breakdown_selected else ""

    driver_exprs: list[str] = [
        f"COALESCE(SUM(src.{col}), 0) AS {col}"
        for col in driver_cols
        if col != metric_col
    ]
    if "CUSTOMERNAME" in available_columns:
        driver_exprs.append("COUNT(DISTINCT src.CUSTOMERNAME) AS NUM_CUSTOMERS")
    if "MATERIALTYPE" in available_columns:
        driver_exprs.append("COUNT(DISTINCT src.MATERIALTYPE) AS NUM_MATERIALS")
    driver_select = ""
    if driver_exprs:
        driver_select = ",\n    " + ",\n    ".join(driver_exprs)

    sql = f"""
WITH completed_years AS (
    SELECT {year_col} AS FINANCIALYEAR, MAX({month_col}) AS MAX_FY_MONTHNO
    FROM {table}
    WHERE {completed_year_where_clause}
    GROUP BY {year_col}
    HAVING MAX({month_col}) = 12
)
SELECT
    {select_breakdown}src.{year_col} AS FINANCIALYEAR,
    cy.MAX_FY_MONTHNO,
    src.{month_col} AS FY_MONTHNO,
    COALESCE(SUM(src.{metric_col}), 0) AS TARGET_VALUE{driver_select}
FROM {table} src
JOIN completed_years cy
    ON src.{year_col} = cy.FINANCIALYEAR
WHERE {where_clause}
GROUP BY {group_breakdown}src.{year_col}, cy.MAX_FY_MONTHNO, src.{month_col}
ORDER BY {order_breakdown}src.{year_col}, src.{month_col}
""".strip()
    contract = {
        "required_columns": [
            "FINANCIALYEAR",
            "FY_MONTHNO",
            "MAX_FY_MONTHNO",
            metric_col,
        ],
        "source_table": table,
        "metric_column": metric_col,
        "driver_columns": driver_cols,
        "breakdown_column": breakdown_selected,
        "policy": dict(plan.get("policy") or {}),
    }
    return sql, contract


def _build_company_recommendation_sql(
    schema_tables: list[dict[str, Any]],
    user_email: str,
    company_name: str,
    year_window: int,
    max_rows: int,
) -> str:
    revenue_table = next(
        (
            table
            for table in schema_tables
            if str(table.get("table") or table.get("name") or "").strip().upper().endswith("VW_GENAI_REVENUE_SUMMARY")
        ),
        None,
    )
    if not revenue_table:
        raise ValueError("Revenue summary view is not available in schema context")

    table_name = str(revenue_table.get("table") or revenue_table.get("name") or "").strip()
    column_names = {
        str(col.get("name") or "").strip().upper()
        for col in (revenue_table.get("columns") or [])
        if str(col.get("name") or "").strip()
    }
    required = {"FINANCIALYEAR", "FY_MONTHNO", "EMAILID", "COMPANYNAME", "NETSALES_FP", "CUSTOMERNAME"}
    if not required.issubset(column_names):
        missing = ", ".join(sorted(required - column_names))
        raise ValueError(f"Revenue recommendation query is missing required columns: {missing}")

    escaped_email = _escape_sql_literal(user_email.strip())
    escaped_company = _escape_sql_literal(company_name.strip())
    product_expr = (
        "COALESCE(NULLIF(TRIM(src.PRODUCT), ''), NULLIF(TRIM(src.PRODUCTGROUP), ''), 'UNSPECIFIED')"
        if "PRODUCT" in column_names and "PRODUCTGROUP" in column_names
        else (
            "COALESCE(NULLIF(TRIM(src.PRODUCT), ''), 'UNSPECIFIED')"
            if "PRODUCT" in column_names
            else "COALESCE(NULLIF(TRIM(src.PRODUCTGROUP), ''), 'UNSPECIFIED')"
        )
    )
    product_group_expr = (
        "COALESCE(NULLIF(TRIM(src.PRODUCTGROUP), ''), 'UNSPECIFIED')"
        if "PRODUCTGROUP" in column_names
        else product_expr
    )
    customer_expr = "COALESCE(NULLIF(TRIM(src.CUSTOMERNAME), ''), 'UNSPECIFIED')"
    safe_year_window = max(1, min(RECOMMENDATION_MAX_YEARS, int(year_window)))
    combo_limit = max(12, min(50, max_rows // safe_year_window))

    return f"""
WITH completed_years AS (
    SELECT FINANCIALYEAR
    FROM {table_name}
    WHERE EMAILID ILIKE '{escaped_email}'
      AND COMPANYNAME ILIKE '{escaped_company}'
    GROUP BY FINANCIALYEAR
    HAVING MAX(FY_MONTHNO) = 12
),
selected_years AS (
    SELECT FINANCIALYEAR
    FROM completed_years
    QUALIFY DENSE_RANK() OVER (ORDER BY FINANCIALYEAR DESC) <= {safe_year_window}
),
yearly_sales AS (
    SELECT
        src.FINANCIALYEAR,
        {product_group_expr} AS PRODUCT_GROUP,
        {product_expr} AS PRODUCT_FOCUS,
        {customer_expr} AS SOLD_TO_CUSTOMER,
        SUM(COALESCE(src.NETSALES_FP, 0)) AS REVENUE
    FROM {table_name} src
    JOIN selected_years sy
        ON src.FINANCIALYEAR = sy.FINANCIALYEAR
    WHERE EMAILID ILIKE '{escaped_email}'
      AND COMPANYNAME ILIKE '{escaped_company}'
    GROUP BY
        src.FINANCIALYEAR,
        {product_group_expr},
        {product_expr},
        {customer_expr}
),
ranked_pairs AS (
    SELECT
        PRODUCT_GROUP,
        PRODUCT_FOCUS,
        SOLD_TO_CUSTOMER,
        SUM(COALESCE(REVENUE, 0)) AS TOTAL_REVENUE,
        ROW_NUMBER() OVER (
            ORDER BY SUM(COALESCE(REVENUE, 0)) DESC, PRODUCT_FOCUS, SOLD_TO_CUSTOMER
        ) AS RN
    FROM yearly_sales
    GROUP BY PRODUCT_GROUP, PRODUCT_FOCUS, SOLD_TO_CUSTOMER
    HAVING SUM(COALESCE(REVENUE, 0)) > 0
)
SELECT
    ys.FINANCIALYEAR,
    ys.PRODUCT_GROUP,
    ys.PRODUCT_FOCUS,
    ys.SOLD_TO_CUSTOMER,
    ys.REVENUE
FROM yearly_sales ys
JOIN ranked_pairs rp
    ON ys.PRODUCT_GROUP = rp.PRODUCT_GROUP
   AND ys.PRODUCT_FOCUS = rp.PRODUCT_FOCUS
   AND ys.SOLD_TO_CUSTOMER = rp.SOLD_TO_CUSTOMER
WHERE rp.RN <= {combo_limit}
ORDER BY ys.PRODUCT_GROUP, ys.PRODUCT_FOCUS, ys.SOLD_TO_CUSTOMER, ys.FINANCIALYEAR
""".strip()


def _history_text(store: SQLHistoryStore, session_id: str, max_turns: int) -> str:
    items = store.history(session_id)[-max_turns:]
    if not items:
        return ""
    lines = []
    total = len(items)
    for position, item in enumerate(items, start=1):
        # Turns are numbered oldest->newest so the model has an explicit,
        # checkable value to report back as context_turn. Position in the
        # text already puts the most recent turn last; the number makes
        # that recency legible instead of implicit, which is what the
        # turn-anchor guardrail below checks against.
        marker = f"[Turn {position}]" + (" (most recent)" if position == total else "")
        lines.append(marker)
        lines.append(f"Q: {item.question}")
        if item.answer:
            lines.append(f"A: {_truncate(item.answer, 400)}")
        if item.sql:
            lines.append(f"SQL: {_truncate(item.sql, 200)}")
        if item.summary:
            lines.append(f"Summary: {item.summary}")
        if item.forecast_context:
            forecast_text = json.dumps(item.forecast_context, ensure_ascii=True)
            lines.append(f"Forecast: {_truncate(forecast_text, 400)}")
    return "\n".join(lines)


# --- Turn-anchor guardrail -------------------------------------------------
# Root cause (see audit "Turn Drift", Pattern 2): classify_intent picks which
# prior turn a follow-up refers to with a single temperature=0 LLM sample and
# no verification. Controlled replay proved that sample is not reproducible
# on identical input -- the same 5-turn history and the same question
# resolved correctly on one run and incorrectly on another. Prompt wording
# alone can't fix sampling variance, so this adds a deterministic check
# *after* the call: when a bare referential follow-up claims to anchor on a
# non-recent turn with no textual justification for the jump, re-resolve it
# against ONLY the most recent turn, where there is no ambiguous turn to
# mis-pick.

_BARE_REFERENTIAL_RE = re.compile(
    r"\b(that|this|it|those|these|same\s+thing|same\s+(question|query|one)|instead|the\s+same)\b",
    re.IGNORECASE,
)
_BARE_REFERENTIAL_MAX_WORDS = 12

_CONTEXT_TURN_STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "for", "in", "on", "at", "to", "and", "or", "is", "are",
        "was", "were", "what", "how", "much", "many", "our", "we", "us", "that", "this",
        "it", "same", "thing", "show", "give", "me", "now", "just", "about", "instead",
        "compare", "with", "by", "break", "down", "last", "financial", "year", "fy",
        "does", "do", "did", "as", "than", "then", "also", "please", "can", "you",
    }
)


def _is_bare_referential_followup(question: str) -> bool:
    """True for short follow-ups that lean entirely on conversational context
    to mean anything: "that", "it", "the same thing", "break that down",
    "compare that with X", "show that as a chart", "instead", etc. These are
    exactly the cases where a wrong turn-anchor is invisible to the user and
    costly -- a normal modification that names its own subject ("only ESG",
    "for South India") is NOT bare and is left to the model as before.
    """
    text = (question or "").strip()
    if not text or not _BARE_REFERENTIAL_RE.search(text):
        return False
    return len(text.split()) <= _BARE_REFERENTIAL_MAX_WORDS


def _content_tokens(text: str | None) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(tok) > 2 and tok not in _CONTEXT_TURN_STOPWORDS
    }


def _turn_text_blob(item: Any) -> str:
    return " ".join(filter(None, [getattr(item, "question", None), getattr(item, "answer", None), getattr(item, "summary", None)]))


def _anchor_is_lexically_justified(question_text: str, anchor_item: Any, latest_item: Any) -> bool:
    """Deterministic sanity check for a claimed jump to a non-recent turn.

    Checks the RAW user question, not the model's standalone_question
    rewrite. Checking the rewrite is circular: when classify_intent drifts,
    it drifts as one coherent unit -- the rewrite and the claimed
    context_turn agree with EACH OTHER (both wrong together) precisely
    because the same call produced both, so the rewrite will always contain
    the claimed anchor's vocabulary. That was tried and live-caught missing
    a real production-shaped failure: "And how does that compare to last
    financial year?" claimed context_turn=3 (a "working-capital summary"
    turn) over the immediately preceding "combined backlog" turn, and the
    rewrite it produced ("How does the working-capital summary... compare
    to last financial year?") duly echoed turn 3's own words, so the
    rewrite-based check called it justified.

    The raw question is a trustworthy, independent signal precisely because
    it comes from the user, not the model under test. True only when the raw
    question itself contains a content word that appears in the claimed
    anchor turn but NOT in the most recent turn. A purely referential
    question ("and how does that compare to last year?") has no content
    words of its own and is never justified, regardless of what either turn
    contains.
    """
    question_tokens = _content_tokens(question_text)
    if not question_tokens:
        return False
    anchor_tokens = _content_tokens(_turn_text_blob(anchor_item))
    latest_tokens = _content_tokens(_turn_text_blob(latest_item))
    distinguishing = anchor_tokens - latest_tokens
    return bool(question_tokens & distinguishing)


def _narrowed_history_text(latest_item: Any) -> str:
    lines = ["[Turn 1] (most recent)", f"Q: {latest_item.question}"]
    if latest_item.answer:
        lines.append(f"A: {_truncate(latest_item.answer, 400)}")
    if latest_item.sql:
        lines.append(f"SQL: {_truncate(latest_item.sql, 200)}")
    if getattr(latest_item, "summary", None):
        lines.append(f"Summary: {latest_item.summary}")
    return "\n".join(lines)


def _reresolve_against_latest_turn_only(
    *,
    intent_prompt: Any,
    fast_llm: Any,
    question_text: str,
    latest_item: Any,
    latest_result: str,
) -> dict[str, Any] | None:
    """Re-run the same intent/rewrite call with history narrowed to ONLY the
    single most recent turn.

    With one candidate turn in view the model cannot mis-anchor -- it can
    only judge whether this question continues that turn or not. Used as the
    deterministic correction when a bare referential follow-up claims to
    anchor elsewhere with no lexical justification (see
    _anchor_is_lexically_justified). Returns None on any failure, in which
    case the caller keeps the original (unverified) result rather than
    blocking the response on this safety net.
    """
    try:
        messages = intent_prompt.format_messages(
            question=question_text,
            history=_narrowed_history_text(latest_item),
            latest_result=latest_result,
        )
        response = fast_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        data = extract_json(content)
        if not isinstance(data, dict):
            return None
        resolved = str(data.get("standalone_question") or "").strip()
        if not resolved:
            return None
        return {
            "resolved_question": resolved,
            "hierarchy_filters": _coerce_hierarchy_filters_payload(data.get("hierarchy_filters")),
        }
    except Exception:
        logger.exception("Turn-anchor guardrail re-resolution failed; keeping original result")
        return None


def _serialize_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


def _rows_to_dicts(columns: List[str], rows: List[tuple]) -> List[Dict[str, Any]]:
    data = []
    for row in rows:
        data.append({col: _serialize_value(val) for col, val in zip(columns, row)})
    return data


def _compact_forecast_context(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, dict) or not payload:
        return None

    compact_points: list[dict[str, Any]] = []
    for item in payload.get("forecast_points") or []:
        if not isinstance(item, dict):
            continue
        period = str(item.get("period") or "").strip()
        if not period:
            continue
        compact_points.append(
            {
                "period": period,
                "value": _serialize_value(item.get("value")),
                "lower_bound": _serialize_value(item.get("lower_bound")),
                "upper_bound": _serialize_value(item.get("upper_bound")),
            }
        )

    return {
        "training_end_fy": _serialize_value(payload.get("training_end_fy")),
        "forecast_fys": [
            _serialize_value(item)
            for item in (payload.get("forecast_fys") or [])
        ],
        "confidence_level": _serialize_value(payload.get("confidence_level")),
        "model_type": _serialize_value(payload.get("model_type")),
        "forecast_points": compact_points,
        "notes": str(payload.get("notes") or "").strip(),
    }


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            numeric = float(text)
            return numeric if math.isfinite(numeric) else None
        except ValueError:
            return None
    return None


def _safe_pct_change(current: float, baseline: float) -> float | None:
    if abs(baseline) < 1e-9:
        return None
    return (current - baseline) / abs(baseline)


def _format_compact_number(value: float) -> str:
    abs_value = abs(value)
    sign = "-" if value < 0 else ""
    if abs_value >= 1_000_000_000:
        return f"{sign}{abs_value / 1_000_000_000:.2f}B"
    if abs_value >= 1_000_000:
        return f"{sign}{abs_value / 1_000_000:.2f}M"
    if abs_value >= 1_000:
        return f"{sign}{abs_value / 1_000:.2f}K"
    return f"{value:.2f}"


def _format_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.1f}%"


def _recommendation_combo_label(item: dict[str, Any]) -> str:
    product = str(item.get("PRODUCT_FOCUS") or item.get("product_focus") or "UNSPECIFIED").strip() or "UNSPECIFIED"
    customer = str(item.get("SOLD_TO_CUSTOMER") or item.get("sold_to_customer") or "UNSPECIFIED").strip() or "UNSPECIFIED"
    return f"{product} with {customer}"


def _build_recommendation_answer(
    rows: List[Dict[str, Any]],
    company_name: str,
    recommendation_years: int,
) -> str:
    if not rows:
        return (
            f"{company_name} recommendations based on the last {recommendation_years} complete financial years "
            "could not be generated because no revenue rows were returned."
        )

    years = sorted(
        {
            int(year_value)
            for year_value in (_to_float(row.get("FINANCIALYEAR")) for row in rows)
            if year_value is not None
        }
    )
    if not years:
        years = []

    combos: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        product_group = str(row.get("PRODUCT_GROUP") or "UNSPECIFIED").strip() or "UNSPECIFIED"
        product_focus = str(row.get("PRODUCT_FOCUS") or product_group).strip() or product_group
        sold_to_customer = str(row.get("SOLD_TO_CUSTOMER") or "UNSPECIFIED").strip() or "UNSPECIFIED"
        year_value = _to_float(row.get("FINANCIALYEAR"))
        if year_value is None:
            continue
        financial_year = int(year_value)
        revenue_value = _to_float(row.get("REVENUE")) or 0.0
        key = (product_group, product_focus, sold_to_customer)
        entry = combos.setdefault(
            key,
            {
                "PRODUCT_GROUP": product_group,
                "PRODUCT_FOCUS": product_focus,
                "SOLD_TO_CUSTOMER": sold_to_customer,
                "BY_YEAR": {},
            },
        )
        by_year = entry["BY_YEAR"]
        by_year[financial_year] = float(by_year.get(financial_year, 0.0)) + revenue_value

    analyses: list[dict[str, Any]] = []
    total_revenue = 0.0
    for entry in combos.values():
        by_year = entry["BY_YEAR"]
        series = [float(by_year.get(year, 0.0)) for year in years]
        non_zero_positions = [idx for idx, value in enumerate(series) if abs(value) > 1e-9]
        if not non_zero_positions:
            continue
        first_idx = non_zero_positions[0]
        last_idx = non_zero_positions[-1]
        first_year = years[first_idx]
        last_year = years[last_idx]
        first_value = series[first_idx]
        last_value = series[last_idx]
        prev_idx = non_zero_positions[-2] if len(non_zero_positions) >= 2 else None
        prev_year = years[prev_idx] if prev_idx is not None else None
        prev_value = series[prev_idx] if prev_idx is not None else None
        total_value = float(sum(series))
        total_revenue += total_value
        overall_change_pct = _safe_pct_change(last_value, first_value)
        recent_change_pct = _safe_pct_change(last_value, prev_value) if prev_value is not None else None
        has_negative = any(value < 0 for value in series)
        analyses.append(
            {
                "PRODUCT_GROUP": entry["PRODUCT_GROUP"],
                "PRODUCT_FOCUS": entry["PRODUCT_FOCUS"],
                "SOLD_TO_CUSTOMER": entry["SOLD_TO_CUSTOMER"],
                "TOTAL_REVENUE": total_value,
                "FIRST_YEAR": first_year,
                "FIRST_REVENUE": first_value,
                "LAST_YEAR": last_year,
                "LAST_REVENUE": last_value,
                "PREV_YEAR": prev_year,
                "PREV_REVENUE": prev_value,
                "OVERALL_CHANGE_PCT": overall_change_pct,
                "RECENT_CHANGE_PCT": recent_change_pct,
                "ACTIVE_YEARS": len(non_zero_positions),
                "HAS_NEGATIVE": has_negative,
            }
        )

    analyses.sort(key=lambda item: item["TOTAL_REVENUE"], reverse=True)
    declining = [
        item
        for item in analyses
        if item["ACTIVE_YEARS"] >= 2
        and item["OVERALL_CHANGE_PCT"] is not None
        and item["OVERALL_CHANGE_PCT"] <= -0.15
    ]
    declining.sort(key=lambda item: (item["OVERALL_CHANGE_PCT"], -item["TOTAL_REVENUE"]))
    growing = [
        item
        for item in analyses
        if item["ACTIVE_YEARS"] >= 2
        and item["OVERALL_CHANGE_PCT"] is not None
        and item["OVERALL_CHANGE_PCT"] >= 0.15
    ]
    growing.sort(key=lambda item: (-item["OVERALL_CHANGE_PCT"], -item["TOTAL_REVENUE"]))
    stable = [
        item
        for item in analyses
        if item["ACTIVE_YEARS"] >= 2
        and item["OVERALL_CHANGE_PCT"] is not None
        and abs(item["OVERALL_CHANGE_PCT"]) <= 0.10
    ]
    stable.sort(key=lambda item: item["TOTAL_REVENUE"], reverse=True)
    negative_rows = [item for item in analyses if item["HAS_NEGATIVE"]]
    negative_rows.sort(key=lambda item: item["LAST_REVENUE"])

    if years:
        year_span = f"FY{years[0]}-FY{years[-1]}"
        effective_years = len(years)
    else:
        year_span = f"last {recommendation_years} complete financial years"
        effective_years = recommendation_years

    intro = (
        f"{company_name} recommendations based on {effective_years} complete financial years ({year_span}). "
        f"The analysis covers {len(analyses)} product-customer combinations with non-zero revenue totaling "
        f"{_format_compact_number(total_revenue)}."
    )

    bullets: list[str] = []
    if analyses:
        top_item = analyses[0]
        bullets.append(
            f"Largest revenue combination: {_recommendation_combo_label(top_item)} delivered "
            f"{_format_compact_number(top_item['TOTAL_REVENUE'])} across {year_span}, with "
            f"FY{top_item['LAST_YEAR']} at {_format_compact_number(top_item['LAST_REVENUE'])}."
        )
    for item in declining[:2]:
        bullets.append(
            f"Decline to address: {_recommendation_combo_label(item)} moved from "
            f"{_format_compact_number(item['FIRST_REVENUE'])} in FY{item['FIRST_YEAR']} to "
            f"{_format_compact_number(item['LAST_REVENUE'])} in FY{item['LAST_YEAR']} "
            f"({_format_pct(item['OVERALL_CHANGE_PCT'])}). Revisit account coverage and recovery actions here."
        )
    for item in growing[:2]:
        bullets.append(
            f"Growth to expand: {_recommendation_combo_label(item)} increased from "
            f"{_format_compact_number(item['FIRST_REVENUE'])} in FY{item['FIRST_YEAR']} to "
            f"{_format_compact_number(item['LAST_REVENUE'])} in FY{item['LAST_YEAR']} "
            f"({_format_pct(item['OVERALL_CHANGE_PCT'])}). This is a candidate for deeper customer penetration."
        )
    if stable:
        stable_item = stable[0]
        bullets.append(
            f"Protect stable demand: {_recommendation_combo_label(stable_item)} stayed broadly steady at "
            f"{_format_compact_number(stable_item['LAST_REVENUE'])} in FY{stable_item['LAST_YEAR']} "
            f"({_format_pct(stable_item['OVERALL_CHANGE_PCT'])} vs FY{stable_item['FIRST_YEAR']})."
        )
    if negative_rows:
        anomaly = negative_rows[0]
        bullets.append(
            f"Data caution: {_recommendation_combo_label(anomaly)} includes negative revenue in the selected window. "
            "Validate whether this reflects returns, credit notes, or a posting adjustment before taking action."
        )
    if not bullets:
        bullets.append(
            "Revenue patterns are too limited to support strong recommendations yet. Try a broader time window or drill into a specific product group."
        )

    return "\n".join([intro, *[f"- {bullet}" for bullet in bullets[:6]]])


def _reconcile_forecast_points_from_breakdown(
    forecast_fys: list[int],
    breakdown_rows: list[dict[str, Any]],
) -> list[dict[str, float | str]]:
    if not forecast_fys or not breakdown_rows:
        return []

    by_period: dict[str, dict[str, float]] = {}
    for row in breakdown_rows:
        period = str(row.get("period") or "").strip()
        if not period:
            continue
        totals = by_period.setdefault(period, {"value": 0.0, "lower": 0.0, "upper": 0.0})
        forecast_value = _to_float(row.get("forecast"))
        lower_value = _to_float(row.get("lower"))
        upper_value = _to_float(row.get("upper"))
        if forecast_value is not None:
            totals["value"] += forecast_value
        if lower_value is not None:
            totals["lower"] += lower_value
        if upper_value is not None:
            totals["upper"] += upper_value

    reconciled: list[dict[str, float | str]] = []
    for fy in forecast_fys:
        period = f"FY{fy}"
        totals = by_period.get(period)
        if not totals:
            return []
        value = max(0.0, totals["value"])
        lower = max(0.0, totals["lower"])
        upper = max(lower, totals["upper"])
        reconciled.append(
            {
                "period": period,
                "value": value,
                "lower_bound": lower,
                "upper_bound": upper,
            }
        )
    return reconciled


def _is_numeric_column(rows: List[Dict[str, Any]], col: str) -> bool:
    values = [_to_float(row.get(col)) for row in rows if row.get(col) is not None]
    return bool(values) and all(value is not None for value in values)


def _numeric_columns(rows: List[Dict[str, Any]], columns: List[str]) -> list[str]:
    return [col for col in columns if _is_numeric_column(rows, col)]


def _max_abs_value(rows: List[Dict[str, Any]], col: str) -> float:
    max_value = 0.0
    for row in rows:
        numeric = _to_float(row.get(col))
        if numeric is None:
            continue
        max_value = max(max_value, abs(numeric))
    return max_value


def _scale_ratio(value_a: float, value_b: float) -> float:
    if value_a <= 0 and value_b <= 0:
        return 0.0
    if value_a == 0 or value_b == 0:
        return float("inf")
    return max(value_a, value_b) / min(value_a, value_b)


def _is_time_column(column: str) -> bool:
    col_u = column.upper()
    # MTH/CALENDAR/PERIOD matter here: the warehouse uses CALENDARMTH and FY_MONTHNO,
    # and without them monthly results were never treated as a time series at all.
    return any(
        token in col_u
        for token in (
            "YEAR", "DATE", "MONTH", "MTH", "QUARTER", "QTR", "WEEK",
            "CALENDAR", "PERIOD", "FISCAL",
        )
    )


def _pick_x_axis(columns: List[str], numeric_cols: list[str]) -> str:
    for col in columns:
        if _is_time_column(col):
            return col
    for col in columns:
        if col not in numeric_cols:
            return col
    return columns[0] if columns else ""


# Human-readable labels for each chart type the frontend can toggle between.
_CHART_TYPE_LABELS: dict[str, str] = {
    "bar": "Bar",
    "hbar": "Horizontal Bar",
    "line": "Line",
    "area": "Area",
    "pie": "Pie",
    "grouped_bar": "Grouped Bar",
    "stacked_bar": "Stacked Bar",
    "multi_line": "Multi-line",
    "table": "Table",
}

# Pie is only offered when the category count is small enough to stay readable.
PIE_MAX_SLICES = 6


def _chart_option(chart_type: str) -> ChartOption:
    return ChartOption(
        chart_type=chart_type,
        label=_CHART_TYPE_LABELS.get(chart_type, chart_type.replace("_", " ").title()),
    )


def _build_chart_options(
    rows: List[Dict[str, Any]],
    columns: List[str],
    question: str,
) -> ChartOptions:
    """Classify the result table shape and return the preset chart types for it.

    Deterministic: dimensions = category/time columns, measures = numeric columns.
    The ordered `options` list is what the frontend renders as toggle pills; the
    first entry is the default selection.
    """
    if not rows or len(rows) <= 1 or not columns:
        return ChartOptions(shape="none")

    numeric_cols = _numeric_columns(rows, columns)
    time_cols = [col for col in columns if _is_time_column(col)]
    # Time columns are always dimensions even when numeric (e.g. FINANCIALYEAR).
    measures = [col for col in numeric_cols if col not in time_cols]
    dimension_cols = [col for col in columns if col not in measures]

    if not dimension_cols:
        # All-numeric, no time: use the first measure as the axis.
        dimension_cols = measures[:1]
        measures = measures[1:]
    if not measures:
        return ChartOptions(shape="none")

    x_col = time_cols[0] if time_cols else dimension_cols[0]
    x_is_time = _is_time_column(x_col)
    # A second dimension (not the x axis) becomes the series / grouping key.
    series_col = next((col for col in dimension_cols if col != x_col), None)
    y_col = measures[0]
    label_count = len({row.get(x_col) for row in rows})

    # "table" is deliberately absent: the result table is rendered separately, so
    # offering it as a chart option duplicated it.
    if series_col is not None:
        shape = "2dim_1measure"
        types = ["grouped_bar", "stacked_bar"]
        if x_is_time:
            types.append("multi_line")
    elif len(measures) >= 2:
        if x_is_time:
            shape = "time_multimeasure"
            types = ["multi_line", "grouped_bar"]
        else:
            shape = "cat_multimeasure"
            types = ["grouped_bar", "stacked_bar", "multi_line"]
    elif x_is_time:
        shape = "time_1measure"
        types = ["line", "area", "bar"]
    else:
        shape = "cat_1measure"
        types = ["bar", "hbar"]
        if label_count <= PIE_MAX_SLICES:
            types.append("pie")

    return ChartOptions(
        shape=shape,
        dimensions=dimension_cols,
        measures=measures,
        x=x_col,
        y=y_col,
        series=series_col,
        title=f"{y_col} by {x_col}" if y_col else f"{x_col} breakdown",
        options=[_chart_option(t) for t in types],
        default=types[0],
    )


_LLM_CHART_TYPES = {
    "bar", "hbar", "line", "area", "pie", "donut", "grouped_bar", "stacked_bar",
    "multi_line", "scatter", "waterfall", "funnel", "treemap", "heatmap",
}
# Charts that are the same view restyled: at most one per axis combination.
_CHART_FAMILY = {
    "bar": "bar", "hbar": "bar",
    "line": "line", "area": "line",
    "pie": "share", "donut": "share",
}


def _short_label(value: str | None, limit: int = 26) -> str:
    """Trim a button caption without cutting mid-word."""
    text = (value or "").strip()
    if len(text) <= limit:
        return text
    clipped = text[:limit].rsplit(" ", 1)[0].rstrip(" ,(-")
    return clipped or text[:limit]


def _validate_chart_picks(
    picks: list,
    rows: list[dict],
    columns: list[str],
) -> list[ChartOption]:
    """Keep only picks that are renderable against the actual result.

    The model names columns from a sample, so every reference has to be checked
    against the real column list. A chart pointing at a column that does not exist
    renders as an empty canvas, which is worse than not offering it.
    """
    numeric = set(_numeric_columns(rows, columns))
    col_set = set(columns)
    validated: list[ChartOption] = []
    seen: set[tuple] = set()
    for pick in picks:
        ctype = (getattr(pick, "chart_type", "") or "").strip().lower()
        if ctype not in _LLM_CHART_TYPES:
            continue
        x = (pick.x or "").strip() or None
        y = (pick.y or "").strip() or None
        series = (pick.series or "").strip() or None
        if x not in col_set or y not in col_set or y not in numeric:
            continue
        if series is not None and series not in col_set:
            series = None
        # Preconditions the model gets wrong often enough to enforce here.
        has_negative = any(
            isinstance(row.get(y), (int, float)) and row.get(y) < 0 for row in rows
        )
        distinct_x = len({row.get(x) for row in rows})
        if ctype in {"pie", "donut"}:
            # Share-of-whole is meaningless with negatives and unreadable past a few slices.
            if distinct_x > PIE_MAX_SLICES or has_negative:
                continue
        if ctype == "treemap":
            # Areas cannot represent negative values.
            if has_negative or distinct_x < 2:
                continue
        if ctype == "heatmap":
            # Needs a genuine second dimension for the other axis.
            if not series or series == x:
                continue
        if ctype == "scatter":
            # Both axes must be measures; a category on x is a bar chart, not a scatter.
            if x not in numeric:
                continue
        if ctype == "funnel":
            if has_negative or distinct_x < 3:
                continue
        if ctype in {"line", "area", "multi_line"} and not _is_time_column(x):
            continue
        # Offering two restylings of the same view over identical axes wastes a slot,
        # and the prompt alone does not reliably prevent it.
        family = _CHART_FAMILY.get(ctype, ctype)
        key = (family, x, y, series)
        if key in seen:
            continue
        seen.add(key)
        validated.append(
            ChartOption(
                chart_type=ctype,
                label=_short_label(pick.label) or ctype.replace("_", " ").title(),
                x=x,
                y=y,
                series=series,
                title=pick.title or f"{y} by {x}",
                reason=pick.reason,
            )
        )
    return validated


def _latest_result_text(store: SQLHistoryStore, session_id: str, max_rows: int = 25) -> str:
    last_item = store.latest(session_id)
    if not last_item:
        return ""
    lines: list[str] = []
    if last_item.rows_sample:
        columns = last_item.columns or list(last_item.rows_sample[0].keys())
        # The classifier decides history-vs-retrieval from this sample, so it needs
        # enough rows to tell whether the answer is already present. Five was too
        # few: it routed to `history` for values that were never in the sample.
        sample = last_item.rows_sample[:max_rows]
        payload = json.dumps(sample, ensure_ascii=True)
        lines.append(f"Latest columns: {', '.join(columns)}")
        lines.append(f"Latest rows: {payload} (showing {len(sample)} of {len(last_item.rows_sample)})")
    if last_item.forecast_context:
        forecast_payload = json.dumps(last_item.forecast_context, ensure_ascii=True)
        lines.append(f"Latest forecast context: {forecast_payload}")
    return "\n".join(lines)


def build_graph(settings: Settings, history_store: SQLHistoryStore, enable_vector_store: bool = True):
    fast_llm = get_fast_llm(settings)
    sql_llm = get_pro_llm(settings)
    answer_llm = fast_llm
    forecast_llm_params: dict[str, Any] = {
        "temperature": float(settings.forecast_llm_temperature),
        "top_p": float(settings.forecast_llm_top_p),
        "top_k": int(settings.forecast_llm_top_k),
    }
    if int(settings.forecast_llm_seed) >= 0:
        forecast_llm_params["seed"] = int(settings.forecast_llm_seed)
    forecast_plan_cache: dict[str, dict[str, Any]] = {}
    forecast_plan_cache_max_entries = 128

    def _invoke_forecast_llm(model: Any, messages: list[Any]) -> Any:
        if isinstance(model, DirectGenAIChat):
            return model.invoke(messages, generation_overrides=forecast_llm_params)
        try:
            return model.bind(**forecast_llm_params).invoke(messages)
        except Exception:
            return model.invoke(messages)

    def _canonical_forecast_planner_question(state: GraphState) -> str:
        metric = str(state.get("forecast_metric") or "revenue").strip() or "revenue"
        filters = state.get("hierarchy_filters") or {}
        parts: list[str] = []
        for key in sorted(str(k).strip().lower() for k in filters.keys()):
            value = str(filters.get(key) or "").strip()
            if value:
                parts.append(f"{key}={value}")
        filters_text = ", ".join(parts) if parts else "none"
        breakdown = str(state.get("breakdown_column") or "").strip() or "none"
        return f"forecast metric={metric}; filters={filters_text}; breakdown={breakdown}"

    def _forecast_plan_cache_key(state: GraphState, planner_question: str) -> str:
        schema_context = state.get("schema_context", "") or ""
        # Cache key only, not a password/security hash.
        schema_hash = hashlib.sha1(schema_context.encode("utf-8", errors="ignore"), usedforsecurity=False).hexdigest()
        return f"{planner_question}::schema={schema_hash}"

    snowflake = SnowflakeClient(settings)
    forecast_engine = ForecastEngine(settings)
    logger.info("Initializing Snowflake connection at startup")
    snowflake.ensure_connection()
    logger.info("Snowflake connection ready")
    sqlite_history = SQLiteHistoryStore(settings.chat_history_db)
    user_profile_store = UserProfileStore(settings.chat_history_db)

    schema_tables = load_schema_from_file(settings.schema_file)
    filter_resolver = FilterValueResolver(settings, snowflake, schema_tables, alias_llm=fast_llm)
    allowed_tables = [
        (item.get("table") or item.get("name") or "").strip()
        for item in schema_tables
        if (item.get("table") or item.get("name") or "").strip()
    ]
    schema_context_full = build_compact_schema_context(
        schema_tables,
        settings.snowflake_database,
        settings.snowflake_schema,
    )
    insight_columns_map = build_insight_columns_map(schema_tables)
    logger.info(
        "Insight column map ready: tables=%d",
        len({tuple(cols) for cols in insight_columns_map.values() if cols}),
    )
    logger.info(
        "Schema context ready: tables=%d allowlist=%d length=%d",
        len(schema_tables),
        len(settings.schema_table_allowlist),
        len(schema_context_full),
    )

    if enable_vector_store:
        logger.info(
            "Example retrieval source: qdrant url=%s collection=%s",
            settings.qdrant_url,
            settings.qdrant_collection,
        )

    intent_prompt = ChatPromptTemplate.from_messages([
        ("system", INTENT_PROMPT),
        ("human", "Question: {question}\nHistory:\n{history}\n{latest_result}")
    ])
    # The schema is byte-identical on every request, so it belongs in the system
    # message: caching only covers a contiguous prefix, and anything placed behind
    # a variable field like {question} can never be cached.
    sql_prompt = ChatPromptTemplate.from_messages([
        ("system", SQL_PROMPT + "\n\nSchema:\n{schema_context}"),
        ("human", "Question: {question}\nUser Email: {user_email}\nSelected Company: {company_name}\nForecast Metric: {forecast_metric}\nForecast Horizon Years: {forecast_horizon_years}\nRecommendation Years: {recommendation_years}\nHierarchy Filters: {hierarchy_filters}\nExamples:\n{example_context}\nPrevious SQL: {previous_sql}")
    ])
    repair_prompt = ChatPromptTemplate.from_messages([
        ("system", SQL_REPAIR_PROMPT),
        ("human", "Question: {question}\nUser Email: {user_email}\nSelected Company: {company_name}\nForecast Metric: {forecast_metric}\nForecast Horizon Years: {forecast_horizon_years}\nRecommendation Years: {recommendation_years}\nHierarchy Filters: {hierarchy_filters}\nSchema:\n{schema_context}\nExamples:\n{example_context}\nInvalid SQL: {sql}\nError: {error}")
    ])
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", ANSWER_PROMPT + "\n\nSchema Context:\n{schema_context}"),
        (
            "human",
            "Question: {question}\nSQL: {sql}\nAssumptions: {assumptions}\nSummary: {summary}\nRows: {rows}\nNeighbor Context Rows:\n{neighbor_rows}\nUser Context: {user_context}",
        )
    ])
    user_profile_prompt = ChatPromptTemplate.from_messages([
        ("system", USER_PROFILE_PROMPT),
        ("human", "Recent questions:\n{questions}\nFrequently viewed columns: {columns}"),
    ])
    recommendation_answer_prompt = ChatPromptTemplate.from_messages([
        ("system", RECOMMENDATION_ANSWER_PROMPT),
        ("human", "Question: {question}\nSelected Company: {company_name}\nRecommendation Years: {recommendation_years}\nSQL: {sql}\nAssumptions: {assumptions}\nSummary: {summary}\nRows: {rows}")
    ])
    non_data_prompt = ChatPromptTemplate.from_messages([
        ("system", NON_DATA_PROMPT),
        ("human", "Question: {question}")
    ])
    clarify_prompt = ChatPromptTemplate.from_messages([
        ("system", CLARIFY_PROMPT),
        ("human", "Question: {question}\nReason: {reason}")
    ])
    follow_up_prompt = ChatPromptTemplate.from_messages([
        ("system", FOLLOW_UP_PROMPT),
        ("human", "Question: {question}\nHistory:\n{history}\nRecent Results: {rows}\nRecent Forecast Context: {forecast_context}")
    ])
    refine_prompt = ChatPromptTemplate.from_messages([
        ("system", REFINE_PROMPT),
        ("human", "Question: {question}\nRow count: {row_count}\nMax rows: {max_rows}\nColumns: {columns}")
    ])
    followup_suggestions_prompt = ChatPromptTemplate.from_messages([
        ("system", FOLLOWUP_SUGGESTIONS_PROMPT),
        ("human", "Question: {question}\nAnswer: {answer}\nSummary: {summary}\nColumns: {columns}\nRows: {rows}")
    ])
    forecast_plan_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You design a forecast data plan from schema for SQL generation.
Return JSON only with keys:
- table: fully qualified table/view name
- metric_column: source numeric metric column for forecast target
- year_column: source year column
- month_column: source month-order column
- email_column: source email/security column
            - filter_columns: object with optional keys category, gtm, subgtm, customer, sbu, bu, brand, cluster, country, company, productgroup, product mapped to source columns
- driver_columns: array of source numeric driver columns (excluding metric_column)
- breakdown_column: optional source breakdown column
- policy: object with optional keys
    - model_candidates: array from [exponential_smoothing, arima, sarimax, xgboost, auto_arima, auto_ets, auto_theta]
    - seasonal_period: int (1..24)
    - min_train_points: int (3..72)
    - sarimax_min_train_points: int (12..96)
    - xgboost_min_train_points: int (12..120)
    - sarimax_dynamic_driver_limit: int (1..12)
    - xgboost_max_lag: int (3..24)
    - fetch_limit_multiplier: int (2..500)
    - fetch_limit_floor: int (500..200000)
    - max_groups: int (1..200)
    - confidence_level: int (70..99)
    - rank_tie_mae_pct: float (0..0.5)
    - xgboost_params: object with n_estimators, max_depth, learning_rate, subsample, colsample_bytree
Rules:
- Use only columns that exist in schema context.
- Choose one table that best satisfies time + metric + filters.
- Prefer stable monthly granularity columns for time.
- Keep driver_columns compact (0..8), numeric only.
- Do not invent columns.
""",
        ),
        (
            "human",
            "Question: {question}\nForecast Metric: {forecast_metric}\nHierarchy Filters: {hierarchy_filters}\nBreakdown Column Hint: {breakdown_column}\nSchema:\n{schema_context}",
        ),
    ])
    chart_selection_prompt = ChatPromptTemplate.from_messages([
        ("system", CHART_SELECTION_PROMPT),
        ("human", "Question: {question}\nColumns: {columns}\nTime columns: {time_columns}\nNumeric columns: {numeric_columns}\nDistinct counts: {distinct_counts}\nRow count: {row_count}\nSample rows: {rows}"),
    ])
    forecast_answer_prompt = ChatPromptTemplate.from_messages([
        ("system", FORECAST_ANSWER_PROMPT),
        ("human", "Question: {question}\nForecast Metric: {metric}\nForecast Result JSON: {forecast_json}\nHistorical Summary: {summary}")
    ])

    def classify_intent(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        session_id = state.get("session_id", "")
        question_text = state.get("question", "")
        last_item = history_store.latest(session_id)
        geo_choice = _forecast_geo_scope_choice(question_text)
        if (
            geo_choice
            and last_item
            and _is_forecast_geo_scope_clarification_answer(last_item.answer)
        ):
            geo_token = _extract_last_geo_token(last_item.question)
            if geo_token:
                question_text = f"{last_item.question} and {geo_choice} {geo_token}"
                logger.info("Forecast geo clarification bound: choice=%s token=%s", geo_choice, geo_token)
        logger.info(
            "Intent classify: session=%s question=%s",
            session_id,
            _preview(question_text),
        )
        restricted_category = _detect_restricted_request(question_text)
        if restricted_category:
            logger.info(
                "Intent restricted (deterministic): category=%s question=%s",
                restricted_category,
                _preview(question_text),
            )
            return _with_timing(
                state,
                "intent_classification",
                started_at,
                {
                    "intent": "restricted",
                    "restricted_category": restricted_category,
                    "question": question_text,
                    "clarification_question": None,
                },
            )
        history_text = _history_text(history_store, session_id, settings.history_max_turns)
        latest_result = _latest_result_text(history_store, session_id)
        messages = intent_prompt.format_messages(
            question=question_text,
            history=history_text,
            latest_result=latest_result,
        )
        response = fast_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        raw_payload: dict[str, Any] = {}
        try:
            data = extract_json(content)
            if isinstance(data, dict):
                raw_payload = dict(data)
                raw_payload["hierarchy_filters"] = _coerce_hierarchy_filters_payload(raw_payload.get("hierarchy_filters"))
            parsed = IntentResult.model_validate(raw_payload)
        except Exception:
            fallback_intent = "forecast" if _looks_like_forecast_question(question_text) else "data_query"
            raw_intent = str(raw_payload.get("intent") or "").strip().lower()
            if raw_intent == "forecast":
                fallback_intent = "forecast"
            fallback_restricted_category = None
            if raw_intent == "restricted":
                fallback_intent = "restricted"
                raw_category = str(raw_payload.get("restricted_category") or "").strip().lower()
                fallback_restricted_category = (
                    raw_category if raw_category in {"sensitive", "schema_backend"} else None
                )
            fallback_metric = str(raw_payload.get("forecast_metric") or "").strip()
            parsed = IntentResult(
                intent=fallback_intent,
                clarification_question=None,
                restricted_category=fallback_restricted_category,
                reason="fallback",
                forecast_metric=fallback_metric,
                hierarchy_filters=_coerce_hierarchy_filters_payload(raw_payload.get("hierarchy_filters")),
            )

        # Pronoun/ellipsis-resolved form of the question. Falls back to the raw
        # question whenever the model omits it or returns something empty.
        resolved_question = (parsed.standalone_question or "").strip() or question_text
        # Deterministic backstop: a reply that only supplies/corrects one filter
        # value ("Use SBU = 'SOLAR'.") is answering the assistant's own prior
        # clarification question, not asking something new. The classifier LLM
        # is instructed to merge such a reply into the original question (see
        # INTENT_PROMPT), but occasionally returns the raw reply verbatim as
        # standalone_question instead -- silently discarding what the user was
        # actually asking and sending SQL generation off with no real question
        # to work from. When that happens, splice the reply onto the previous
        # turn's original question ourselves rather than trusting the LLM.
        _looks_like_short_clarification_reply = bool(
            re.match(r"^use\s+", question_text.strip(), flags=re.IGNORECASE)
            and len(question_text.split()) <= 20
        )
        if (
            (_looks_like_filter_correction(question_text) or _looks_like_short_clarification_reply)
            and resolved_question.strip().lower().rstrip(".") == question_text.strip().lower().rstrip(".")
        ):
            prev_item = history_store.latest(session_id)
            if prev_item and prev_item.question and prev_item.question.strip().lower() != question_text.strip().lower():
                resolved_question = f"{prev_item.question.rstrip('?. ')} ({question_text.rstrip('. ')})"
                logger.info(
                    "Filter-correction reply merged with prior question: resolved=%s",
                    _preview(resolved_question, 200),
                )
        logger.info(
            "Intent result: intent=%s followup=%s clarification=%s resolved=%s raw=%s",
            parsed.intent,
            parsed.followup_action,
            _preview(parsed.clarification_question, 160),
            _preview(resolved_question, 200),
            _preview(content, 200),
        )
        # Turn-anchor guardrail: a bare referential follow-up ("that", "it",
        # "the same thing", "break that down", "instead"...) that claims to
        # anchor on a turn other than the most recent one, with no textual
        # justification for the jump, is exactly the failure mode proven
        # non-reproducible by controlled replay (audit "Turn Drift",
        # Pattern 2: identical 5-turn history + identical question resolved
        # correctly on one run, incorrectly on another, at temperature=0).
        # Re-resolve against ONLY the most recent turn in that case, where
        # there is no wrong turn left for the model to pick.
        history_items = history_store.history(session_id)[-settings.history_max_turns:]
        turn_count = len(history_items)
        # getattr, not parsed.context_turn: IntentResult may not declare this
        # field yet if app/models.py couldn't be updated alongside this file
        # (Pydantic silently drops undeclared keys from raw_payload rather
        # than erroring, but a bare attribute access would raise). Falling
        # back to None just means the guardrail never has a turn number to
        # check -- inert, not broken -- until models.py adds the field.
        claimed_turn = getattr(parsed, "context_turn", None)
        hierarchy_filters_source = parsed.hierarchy_filters or {}
        if (
            turn_count >= 2
            and claimed_turn is not None
            and 1 <= claimed_turn <= turn_count
            and claimed_turn != turn_count
            and _is_bare_referential_followup(question_text)
        ):
            anchor_item = history_items[claimed_turn - 1]
            latest_item = history_items[-1]
            if not _anchor_is_lexically_justified(question_text, anchor_item, latest_item):
                logger.warning(
                    "Turn-anchor guardrail triggered: session=%s question=%s claimed_turn=%s/%s "
                    "unjustified_resolved=%s -- re-resolving against most recent turn only",
                    session_id,
                    _preview(question_text, 160),
                    claimed_turn,
                    turn_count,
                    _preview(resolved_question, 160),
                )
                correction = _reresolve_against_latest_turn_only(
                    intent_prompt=intent_prompt,
                    fast_llm=fast_llm,
                    question_text=question_text,
                    latest_item=latest_item,
                    latest_result=latest_result,
                )
                if correction:
                    resolved_question = correction["resolved_question"]
                    if correction.get("hierarchy_filters"):
                        hierarchy_filters_source = correction["hierarchy_filters"]
                    logger.info(
                        "Turn-anchor guardrail correction applied: resolved=%s",
                        _preview(resolved_question, 200),
                    )
        merged_filters = _merge_hierarchy_filters(hierarchy_filters_source, question_text)
        company_name = (state.get("company_name") or "").strip()
        if not company_name and merged_filters.get("company"):
            company_name = str(merged_filters.get("company") or "").strip()
        if company_name:
            merged_filters["company"] = company_name
        horizon = parsed.forecast_horizon_years or settings.forecast_horizon_years
        if horizon < 1:
            horizon = 1
        recommendation_years = _extract_year_window_from_question(
            question_text,
            RECOMMENDATION_DEFAULT_YEARS,
        )
        intent = parsed.intent
        clarification = parsed.clarification_question
        llm_restricted_category: str | None = None
        if intent == "restricted":
            llm_restricted_category = (
                parsed.restricted_category
                or _detect_restricted_request(question_text)
                or "schema_backend"
            )
            clarification = None
        if intent == "forecast" and not _looks_like_forecast_question(question_text):
            intent = "data_query"
            clarification = None
        if intent == "needs_clarification" and _is_time_period_only_clarification(clarification):
            logger.info(
                "Suppressing time-period-only clarification, defaulting to data_query: %s",
                _preview(clarification, 160),
            )
            intent = "data_query"
            clarification = None
        if intent == "follow_up" and _looks_like_forecast_question(question_text):
            intent = "forecast"
            clarification = None
        if intent == "recommendation" and (
            not _looks_like_recommendation_question(state.get("question"))
            or _NON_PRODUCT_METRIC_RE.search(state.get("question") or "")
        ):
            intent = "data_query"
        if (
            intent != "restricted"
            and _looks_like_recommendation_question(question_text)
            and not _looks_like_forecast_question(question_text)
            and not _NON_PRODUCT_METRIC_RE.search(question_text or "")
        ):
            if not company_name:
                intent = "needs_clarification"
                clarification = "Include the company name in your question to generate company-specific recommendations."
            else:
                intent = "recommendation"
                clarification = None
        # A "just use reasonable defaults" reply to our own clarification question means the
        # user declined to pick a value. The classifier LLM sees the pending clarification in
        # history and tends to re-ask it verbatim, which never lets best_effort_filters reach
        # filter resolution / SQL generation. Resume the original question instead -- except
        # for the missing-company recommendation clarification, which has no safe default.
        best_effort_reply = bool(BEST_EFFORT_REPLY_RE.search(state.get("question") or "")) and (
            _previous_turn_was_clarification(last_item)
        )
        if best_effort_reply and last_item and last_item.question:
            # The user declined to choose, so the resumed question must not name any of the
            # options we offered. The classifier otherwise tends to splice the first listed
            # option into the rewrite (seen: "strategic partner portfolios" -> "SOLAR
            # portfolios", SOLAR being an unrelated closest-string candidate), which bypasses
            # the confidence guard in FilterValueResolver entirely.
            original_lower = last_item.question.lower()
            resolved_lower = resolved_question.lower()
            injected_options = [
                option
                # Quotes only, not apostrophes: "couldn't" would otherwise shift every pair.
                for option in re.findall(r"(?<![A-Za-z])'([^']{2,}?)'(?![A-Za-z])", last_item.answer or "")
                if option.lower() in resolved_lower and option.lower() not in original_lower
            ]
            if injected_options:
                logger.info(
                    "Best-effort reply: resolved question picked offered option(s) %s the user never chose; "
                    "reverting to the original question",
                    injected_options[:5],
                )
                resolved_question = last_item.question
        if best_effort_reply and intent == "needs_clarification":
            if resolved_question.strip().lower().rstrip(".") == question_text.strip().lower().rstrip(".") and (
                last_item and last_item.question
            ):
                resolved_question = last_item.question
            resumed_is_recommendation = (
                _looks_like_recommendation_question(resolved_question)
                and not _looks_like_forecast_question(resolved_question)
                and not _NON_PRODUCT_METRIC_RE.search(resolved_question or "")
            )
            if not (resumed_is_recommendation and not company_name):
                if _looks_like_forecast_question(resolved_question):
                    intent = "forecast"
                elif resumed_is_recommendation:
                    intent = "recommendation"
                else:
                    intent = "data_query"
                logger.info(
                    "Best-effort reply to clarification: resuming as %s instead of re-asking: resolved=%s",
                    intent,
                    _preview(resolved_question, 200),
                )
                clarification = None
        return _with_timing(
            state,
            "intent_classification",
            started_at,
            {
                "intent": intent,
                "clarification_question": clarification,
                "restricted_category": llm_restricted_category,
                "question": question_text,
                "resolved_question": resolved_question,
                "followup_action": parsed.followup_action,
                "company_name": company_name or None,
                "forecast_metric": parsed.forecast_metric or "",
                "forecast_horizon_years": horizon,
                "recommendation_years": recommendation_years,
                "hierarchy_filters": merged_filters,
                "breakdown_column": _infer_breakdown_column(question_text),
                "best_effort_filters": best_effort_reply,
            },
        )

    def retrieve_context(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        schema_context = schema_context_full
        example_context = ""
        if enable_vector_store:
            # Embed the resolved question: a raw follow-up like "what about last
            # year?" carries no retrievable signal on its own.
            question = state.get("resolved_question") or state["question"]
            example_context = retrieve_examples_from_qdrant(settings, question, settings.example_top_k)
        logger.info(
            "Context retrieved: schema_len=%d examples_len=%d examples_top_k=%d",
            len(schema_context),
            len(example_context),
            settings.example_top_k,
        )
        _log_prompt_references(example_context)
        return _with_timing(
            state,
            "context_retrieval",
            started_at,
            {"schema_context": schema_context, "example_context": example_context},
        )

    def resolve_hierarchy_filters(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        filters = state.get("hierarchy_filters") or {}
        last_item = history_store.latest(state.get("session_id", ""))
        if str(state.get("intent") or "").lower() == "forecast" and last_item and last_item.forecast_context:
            geo_token = _extract_last_geo_token(state.get("question"))
            if geo_token and geo_token.casefold() == str(last_item.forecast_context.get("geo_scope_value") or "").casefold() and _has_implicit_geo_phrase(state.get("question")):
                return _with_timing(
                    state,
                    "filter_resolution",
                    started_at,
                    {
                        "intent": "needs_clarification",
                        "clarification_question": _forecast_geo_scope_clarification_question(geo_token),
                    },
                )
        if not filters:
            return _with_timing(state, "filter_resolution", started_at, {})
        try:
            resolved, matches, ambiguities = filter_resolver.resolve_filters_with_ambiguity(
                filters, allow_ambiguity=not state.get("best_effort_filters")
            )
        except Exception as exc:
            logger.warning("Filter resolution skipped: %s", exc)
            return _with_timing(state, "filter_resolution", started_at, {})

        # Forecast queries often mention a brand name without saying "brand" explicitly
        # (for example "forecast for Microsoft in UAE"). If customer matching is ambiguous,
        # but the same raw value resolves cleanly to BUSINESSBRAND, prefer brand routing.
        if _should_attempt_forecast_customer_brand_remap(
            intent=str(state.get("intent") or ""),
            question=state.get("question"),
            filters=filters,
            resolved=resolved,
            ambiguities=ambiguities,
        ):
            non_customer_ambiguities = [item for item in ambiguities if item.key != "customer"]
            customer_ambiguities = [item for item in ambiguities if item.key == "customer"]
            if customer_ambiguities and not non_customer_ambiguities:
                raw_customer_value = str(
                    filters.get("customer")
                    or customer_ambiguities[0].input_value
                    or ""
                ).strip()
                if raw_customer_value:
                    try:
                        brand_resolved, brand_matches, brand_ambiguities = filter_resolver.resolve_filters_with_ambiguity(
                            {"brand": raw_customer_value}
                        )
                    except Exception as exc:
                        logger.warning("Forecast customer->brand remap check failed: %s", exc)
                    else:
                        if brand_resolved.get("brand") and brand_matches and not brand_ambiguities:
                            merged = dict(filters)
                            merged.pop("customer", None)
                            merged.update(resolved)
                            merged["brand"] = str(brand_resolved["brand"])
                            logger.info(
                                "Filter: remapped ambiguous customer='%s' to brand='%s' for forecast",
                                raw_customer_value,
                                merged["brand"],
                            )
                            return _with_timing(
                                state,
                                "filter_resolution",
                                started_at,
                                {"hierarchy_filters": merged},
                            )

        if ambiguities:
            ambiguity_payload = _filter_ambiguity_payload(ambiguities)
            logger.info("Filter ambiguity detected: %s", json.dumps(ambiguity_payload, ensure_ascii=True))
            return _with_timing(
                state,
                "filter_resolution",
                started_at,
                {
                    "intent": "needs_clarification",
                    "filter_ambiguities": ambiguity_payload,
                    "clarification_question": _format_filter_ambiguity_question(ambiguity_payload),
                },
            )
        if matches:
            logger.info(
                "Filter resolution matches: %s",
                json.dumps(
                    [
                        {
                            "key": item.key,
                            "column": item.column,
                            "input": item.input_value,
                            "matched": item.matched_value,
                            "confidence": item.confidence,
                        }
                        for item in matches
                    ],
                    ensure_ascii=True,
                ),
            )
        # Fail closed. A key the resolver could have matched but did not is a guess,
        # not a fact, and the SQL prompt tells the model that hierarchy filter values
        # are already resolved and must be applied verbatim. Forwarding an unmatched
        # guess therefore turns it into a WHERE clause the user never asked for -
        # "revenue for msg for FY 2025" became COUNTRYNAME = 'msg for FY 2025'.
        # Keys the resolver has no column for (e.g. company) are left untouched.
        # resolve_filters_with_ambiguity echoes a value back in `resolved` even when it
        # matched nothing, so `matches` is the only proof a value exists in the database.
        question_text_filters = _extract_hierarchy_filters_from_question(state.get("question"))
        weak_matches = [item for item in matches if _is_weak_question_text_match(item, question_text_filters)]
        if weak_matches:
            logger.info(
                "Filter: rejected weak question-text match %s",
                json.dumps(
                    [{"key": m.key, "input": m.input_value, "matched": m.matched_value, "confidence": m.confidence} for m in weak_matches],
                    ensure_ascii=True,
                ),
            )
            matches = [item for item in matches if item not in weak_matches]
        verified_keys = {item.key for item in matches}
        dropped = sorted(
            key
            for key in filters
            if key in FILTER_KEY_TO_COLUMN and key not in verified_keys
        )
        if dropped:
            logger.info(
                "Filter: dropped unresolved %s",
                json.dumps({key: filters.get(key) for key in dropped}, ensure_ascii=True),
            )
        merged = {key: value for key, value in filters.items() if key not in dropped}
        merged.update({key: value for key, value in resolved.items() if key not in dropped})
        if not merged:
            return _with_timing(state, "filter_resolution", started_at, {"hierarchy_filters": {}})
        category_remap = _try_remap_unqualified_forecast_taxonomy_to_category(
            intent=str(state.get("intent") or ""),
            question=state.get("question"),
            filters=filters,
            resolved=resolved,
            filter_resolver=filter_resolver,
        )
        if category_remap:
            merged = category_remap
        if str(state.get("intent") or "").lower() == "forecast" and merged.get("cluster") and merged.get("country"):
            geo_pref = _forecast_geo_scope_preference(state.get("question"))
            if not geo_pref:
                return _with_timing(
                    state,
                    "filter_resolution",
                    started_at,
                    {
                        "intent": "needs_clarification",
                        "clarification_question": _forecast_geo_scope_clarification_question(_extract_last_geo_token(state.get("question")) or "this value"),
                    },
                )
            if geo_pref == "region":
                merged.pop("country", None)
            elif geo_pref == "country":
                merged.pop("cluster", None)
        if _should_prefer_cluster_over_country_for_forecast(
            intent=str(state.get("intent") or ""),
            question=state.get("question"),
            filters=merged,
        ):
            dropped_country = merged.pop("country", None)
            if dropped_country:
                logger.info(
                    "Filter: forecast region precedence applied; dropped country='%s' because question is region-scoped",
                    dropped_country,
                )
        # If 'company' was extracted from the question but no explicit 'brand' filter exists,
        # check whether the value matches a BUSINESSBRAND cached value. If it does, remap
        # company -> brand so forecast SQL (which is built programmatically) uses
        # BUSINESSBRAND instead of COMPANYNAME, preventing "No rows returned" errors
        # when the entity is a brand (e.g. "Apple") rather than a COMPANYNAME.
        _company_val = merged.get("company", "")
        if _company_val and not merged.get("brand"):
            try:
                _brand_resolved, _brand_matches, _ = filter_resolver.resolve_filters_with_ambiguity(
                    {"brand": _company_val}
                )
                if _brand_resolved.get("brand") and _brand_matches:
                    merged["brand"] = _brand_resolved["brand"]
                    merged.pop("company", None)
                    logger.info(
                        "Filter: remapped company='%s' to brand='%s' (matched BUSINESSBRAND)",
                        _company_val,
                        _brand_resolved["brand"],
                    )
            except Exception as _remap_exc:
                logger.warning("Company->brand remap check failed: %s", _remap_exc)
        return _with_timing(
            state,
            "filter_resolution",
            started_at,
            {"hierarchy_filters": merged},
        )

    def generate_sql(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        # Recommendation-intent questions used to always take the hardcoded, question-blind
        # _build_company_recommendation_sql path below. That path only ever ranks product/customer
        # revenue combinations, so it silently produced the same generic answer regardless of what
        # was actually asked (cross-sell, pricing, CEO priorities, etc.). Recommendation-intent
        # questions now fall through to the same flexible LLM SQL generation used for data_query
        # (the SQL_PROMPT already has recommendation-specific guidance). The hardcoded builder is
        # kept as a last-resort fallback — see recommendation_fallback_sql below and
        # route_validation/route_after_execute — only used if the flexible attempt fails validation
        # or execution even after a repair attempt, so this is strictly additive: it can only help
        # cases that would otherwise have hit the "error" node, never change an already-succeeding path.

        if state.get("intent") == "forecast":
            forecast_plan: dict[str, Any] | None = None
            try:
                planner_question = _canonical_forecast_planner_question(state)
                cache_key = _forecast_plan_cache_key(state, planner_question)
                cached_plan = forecast_plan_cache.get(cache_key)
                if isinstance(cached_plan, dict):
                    forecast_plan = dict(cached_plan)
                    logger.info("Forecast planner cache hit: key=%s", _preview(cache_key, 120))
                else:
                    planning_messages = forecast_plan_prompt.format_messages(
                        question=planner_question,
                        forecast_metric=state.get("forecast_metric") or "",
                        hierarchy_filters=json.dumps(state.get("hierarchy_filters") or {}, ensure_ascii=True),
                        breakdown_column=state.get("breakdown_column") or "",
                        schema_context=state.get("schema_context", ""),
                    )
                    planning_response = _invoke_forecast_llm(sql_llm, planning_messages)
                    planning_content = (
                        planning_response.content if hasattr(planning_response, "content") else str(planning_response)
                    )
                    parsed_plan = extract_json(planning_content)
                    if isinstance(parsed_plan, dict):
                        forecast_plan = parsed_plan
                        forecast_plan_cache[cache_key] = dict(parsed_plan)
                        if len(forecast_plan_cache) > forecast_plan_cache_max_entries:
                            oldest_key = next(iter(forecast_plan_cache))
                            forecast_plan_cache.pop(oldest_key, None)
                        logger.info("Forecast planner cache store: key=%s", _preview(cache_key, 120))
            except Exception:
                forecast_plan = None

            try:
                sql, contract = _build_forecast_training_sql(
                    schema_tables=schema_tables,
                    user_email=state.get("user_email") or "",
                    metric=state.get("forecast_metric") or "",
                    hierarchy_filters=state.get("hierarchy_filters") or {},
                    breakdown_column=state.get("breakdown_column"),
                    forecast_plan=forecast_plan,
                )
            except Exception as exc:
                logger.warning("Forecast planner failure: %s", exc)
                return _with_timing(
                    state,
                    "sql_generation",
                    started_at,
                    {
                        "sql": "",
                        "sql_assumptions": "Forecast planner could not resolve required columns from schema.",
                        "forecast_contract": {},
                    },
                )
            logger.info("SQL generate (forecast schema+agentic): %s", _preview(sql, 400))
            sql, assumptions, _ = _canonicalize_sql_with_filter_values(
                sql,
                "Forecast training uses completed financial years only (MAX(FY_MONTHNO)=12).",
                filter_resolver,
                allow_ambiguity=not state.get("best_effort_filters"),
            )
            sql, in_notes = _canonicalize_forecast_country_in_literals(
                sql,
                state.get("hierarchy_filters") or {},
                filter_resolver,
            )
            if in_notes:
                notes_text = " ".join(in_notes)
                if assumptions:
                    assumptions = f"{assumptions} {notes_text}"
                else:
                    assumptions = notes_text
            return _with_timing(
                state,
                "sql_generation",
                started_at,
                {
                    "sql": sql,
                    "sql_assumptions": assumptions,
                    "forecast_contract": contract,
                },
            )

        previous_sql = history_store.latest_sql(state.get("session_id", "")) or ""
        sql_question = state.get("resolved_question") or state["question"]
        logger.info(
            "SQL generate: question=%s previous_sql=%s schema_len=%d examples_len=%d",
            _preview(sql_question, 160),
            _preview(previous_sql, 160),
            len(state.get("schema_context", "")),
            len(state.get("example_context", "")),
        )
        _log_prompt_references(state.get("example_context", ""))
        messages = sql_prompt.format_messages(
            question=sql_question,
            user_email=state.get("user_email") or "",
            company_name=state.get("company_name") or "",
            forecast_metric=state.get("forecast_metric") or "",
            forecast_horizon_years=state.get("forecast_horizon_years") or "",
            recommendation_years=state.get("recommendation_years") or "",
            hierarchy_filters=_sql_prompt_hierarchy_filters(state, settings.hierarchy_filter_mode),
            schema_context=state.get("schema_context", ""),
            example_context=state.get("example_context", ""),
            previous_sql=previous_sql,
        )
        logger.info("SQL generation prompt (full):\n%s", _format_messages_for_log(messages))
        response = sql_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        no_data_reason: str | None = None
        try:
            data = extract_json(content)
            parsed = SQLGenerationResult.model_validate(data)
            sql = parsed.sql
            assumptions = _normalize_assumptions(parsed.assumptions)
            no_data_reason = (parsed.no_data_reason or "").strip() or None
        except Exception:
            sql = content.strip()
            assumptions = None
        if no_data_reason and not sql.strip():
            # Model determined no schema concept matches the question. Skip SQL
            # validation/execution entirely (an empty sql would fail the EMAILID-filter
            # check anyway) and answer directly via the existing clarify node.
            logger.info("SQL generation: no schema match, no_data_reason=%s", _preview(no_data_reason, 200))
            return _with_timing(
                state,
                "sql_generation",
                started_at,
                {
                    "sql": "",
                    "sql_assumptions": assumptions,
                    "no_data_reason": no_data_reason,
                    "clarification_question": no_data_reason,
                },
            )
        sql, assumptions, ambiguities = _canonicalize_sql_with_filter_values(
            sql, assumptions, filter_resolver, question=sql_question,
            allow_ambiguity=not state.get("best_effort_filters"),
        )
        if ambiguities:
            ambiguity_payload = _filter_ambiguity_payload(ambiguities)
            logger.info(
                "SQL filter literal ambiguity detected post-generation: %s",
                json.dumps(ambiguity_payload, ensure_ascii=True),
            )
            return _with_timing(
                state,
                "sql_generation",
                started_at,
                {
                    "intent": "needs_clarification",
                    "filter_ambiguities": ambiguity_payload,
                    "clarification_question": _format_filter_ambiguity_question(ambiguity_payload),
                },
            )
        logger.info(
            "SQL generated: sql=%s assumptions=%s raw=%s",
            _preview(sql, 260),
            _preview(assumptions, 160),
            _preview(content, 200),
        )
        return _with_timing(
            state,
            "sql_generation",
            started_at,
            {"sql": sql, "sql_assumptions": assumptions},
        )

    def repair_sql(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        attempt = int(state.get("sql_repair_count") or 0) + 1
        repairs_exhausted = attempt >= SQL_REPAIR_MAX_ATTEMPTS
        logger.info("SQL repair attempt %d/%d: error=%s", attempt, SQL_REPAIR_MAX_ATTEMPTS, _preview(state.get("sql_error"), 160))
        _log_prompt_references(state.get("example_context", ""))
        messages = repair_prompt.format_messages(
            question=state["question"],
            user_email=state.get("user_email") or "",
            company_name=state.get("company_name") or "",
            forecast_metric=state.get("forecast_metric") or "",
            forecast_horizon_years=state.get("forecast_horizon_years") or "",
            recommendation_years=state.get("recommendation_years") or "",
            hierarchy_filters=json.dumps(state.get("hierarchy_filters") or {}, ensure_ascii=True),
            schema_context=state.get("schema_context", ""),
            example_context=state.get("example_context", ""),
            sql=state.get("sql", ""),
            error=state.get("sql_error", ""),
        )
        response = (fast_llm if attempt == 1 else sql_llm).invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        no_data_reason: str | None = None
        try:
            data = extract_json(content)
            parsed = SQLGenerationResult.model_validate(data)
            sql = parsed.sql
            assumptions = _normalize_assumptions(parsed.assumptions)
            no_data_reason = (parsed.no_data_reason or "").strip() or None
        except Exception:
            sql = content.strip()
            assumptions = None
        if no_data_reason and not sql.strip():
            logger.info("SQL repair: no schema match, no_data_reason=%s", _preview(no_data_reason, 200))
            return _with_timing(
                state,
                "sql_repair",
                started_at,
                {
                    "sql": "",
                    "sql_assumptions": assumptions,
                    "no_data_reason": no_data_reason,
                    "clarification_question": no_data_reason,
                    "sql_repair_attempted": True,
                    "sql_repair_count": attempt,
                },
            )
        sql, assumptions, _ = _canonicalize_sql_with_filter_values(
            sql, assumptions, filter_resolver, allow_ambiguity=not state.get("best_effort_filters")
        )
        logger.info(
            "SQL repaired: sql=%s assumptions=%s raw=%s",
            _preview(sql, 260),
            _preview(assumptions, 160),
            _preview(content, 200),
        )
        return _with_timing(
            state,
            "sql_repair",
            started_at,
            {
                "sql": sql,
                "sql_assumptions": assumptions,
                "sql_repair_attempted": repairs_exhausted,
                "sql_repair_count": attempt,
            },
        )

    def recommendation_fallback_sql(state: GraphState) -> GraphState:
        # Last resort for recommendation-intent questions only, reached exclusively when the
        # flexible LLM-generated SQL has already failed validation/execution AND the one repair
        # attempt also failed (see route_validation / route_after_execute). Deterministic and
        # known-valid, so this guarantees a real answer instead of a hard error, at the cost of
        # falling back to the generic product/customer revenue shape for this one turn.
        started_at = time.perf_counter()
        company_name = (state.get("company_name") or "").strip()
        year_window = int(state.get("recommendation_years") or RECOMMENDATION_DEFAULT_YEARS)
        try:
            sql = _build_company_recommendation_sql(
                schema_tables=schema_tables,
                user_email=state.get("user_email") or "",
                company_name=company_name,
                year_window=year_window,
                max_rows=settings.max_rows,
            )
        except Exception as exc:
            logger.warning("Recommendation fallback SQL planner failure: %s", exc)
            return _with_timing(
                state,
                "sql_generation_fallback",
                started_at,
                {
                    "sql": "",
                    "sql_assumptions": f"Recommendation planner could not prepare a company-scoped revenue query: {exc}",
                    "recommendation_fallback_attempted": True,
                },
            )
        logger.info("SQL generate (recommendation fallback): %s", _preview(sql, 400))
        assumptions = (
            f"Recommendation analysis uses the most recent {year_window} complete financial years "
            f"for company {company_name}."
        )
        sql, assumptions, _ = _canonicalize_sql_with_filter_values(
            sql, assumptions, filter_resolver, allow_ambiguity=not state.get("best_effort_filters")
        )
        return _with_timing(
            state,
            "sql_generation_fallback",
            started_at,
            {
                "sql": sql,
                "sql_assumptions": assumptions,
                "recommendation_fallback_attempted": True,
                "sql_error": None,
            },
        )

    def validate_sql_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        sql = state.get("sql", "")
        require_company_filter = bool((state.get("company_name") or "").strip()) and state.get("intent") != "forecast"
        is_valid, error = validate_sql(
            sql,
            allowed_tables=allowed_tables,
            require_company_filter=require_company_filter,
        )
        if is_valid and state.get("intent") == "forecast":
            is_contract_valid, contract_error = validate_forecast_sql_contract(
                sql,
                state.get("forecast_contract"),
            )
            if not is_contract_valid:
                is_valid = False
                error = contract_error
        # Fetch up to the insight budget, not the display cap: the insight step reads
        # far more rows than the table preview shows.
        limited_sql = apply_limit(sql, settings.insight_fetch_rows + 1) if is_valid else ""
        logger.info("SQL validate: valid=%s error=%s", is_valid, _preview(error, 180))
        return _with_timing(
            state,
            "sql_validation",
            started_at,
            {"sql_valid": is_valid, "sql_error": error, "limited_sql": limited_sql},
        )

    def _kick_off_neighbor(primary_sql: str) -> Future | None:
        if not primary_sql:
            return None
        neighbor_sql = build_neighbor_sql(
            primary_sql,
            allowed_tables=allowed_tables,
            insight_columns_by_table=insight_columns_map,
            limit=NEIGHBOR_LIMIT,
        )
        if not neighbor_sql:
            return None
        valid, err = validate_sql(neighbor_sql, allowed_tables=allowed_tables)
        if not valid:
            logger.info("Neighbor SQL rejected by validator: %s", err)
            return None

        def _run() -> list[dict[str, Any]]:
            started = time.perf_counter()
            cols, raw_rows = snowflake.execute(neighbor_sql, NEIGHBOR_LIMIT + 1)
            payload = _rows_to_dicts(cols, raw_rows)[:NEIGHBOR_LIMIT]
            logger.info(
                "Timing: neighbor_fetch_db=%.3fs rows=%d",
                max(0.0, time.perf_counter() - started),
                len(payload),
            )
            return payload

        logger.info("Neighbor SQL (deep insight): %s", _preview(neighbor_sql, 240))
        return _neighbor_executor.submit(_run)

    def execute_sql_node(state: GraphState) -> GraphState:
        total_started_at = time.perf_counter()
        db_started_at = time.perf_counter()
        is_forecast_query = state.get("intent") == "forecast"
        neighbor_future = _kick_off_neighbor(state.get("sql", ""))
        try:
            fetch_limit = settings.insight_fetch_rows + 1
            if is_forecast_query:
                policy = state.get("forecast_contract", {}).get("policy") or {}
                try:
                    multiplier = max(2, min(500, int(policy.get("fetch_limit_multiplier", 50))))
                except Exception:
                    multiplier = 50
                try:
                    floor = max(500, min(200000, int(policy.get("fetch_limit_floor", 5000))))
                except Exception:
                    floor = 5000
                fetch_limit = max(settings.max_rows * multiplier, floor)
            logger.info("SQL execute: limit=%d sql=%s", fetch_limit, _preview(state.get("limited_sql", ""), 240))
            columns, rows = snowflake.execute(state["limited_sql"], fetch_limit)
        except Exception as exc:
            db_elapsed = max(0.0, time.perf_counter() - db_started_at)
            total_elapsed = max(0.0, time.perf_counter() - total_started_at)
            logger.info("Timing: sql_execution_db=%.3fs", db_elapsed)
            logger.info("Timing: sql_execution_total=%.3fs", total_elapsed)
            logger.exception("SQL execute failed: %s", exc)
            if neighbor_future is not None:
                neighbor_future.cancel()
            return {"sql_error": str(exc)}
        db_elapsed = max(0.0, time.perf_counter() - db_started_at)
        extraction_started_at = time.perf_counter()
        too_many = len(rows) > settings.max_rows
        # Overflowed even the insight fetch: the only case we still cannot describe.
        overflowed_insight = len(rows) > settings.insight_fetch_rows
        trimmed = rows[: settings.max_rows]
        if is_forecast_query:
            too_many = False
            overflowed_insight = False
            trimmed = rows
        rows_payload = _rows_to_dicts(columns, trimmed)
        # Wider slice for the insight step only; `rows` stays capped for the table
        # preview, chart, history and API response.
        insight_rows = _rows_to_dicts(columns, rows[: settings.insight_fetch_rows])
        extraction_elapsed = max(0.0, time.perf_counter() - extraction_started_at)
        total_elapsed = max(0.0, time.perf_counter() - total_started_at)
        logger.info("Timing: sql_execution_db=%.3fs", db_elapsed)
        logger.info("Timing: data_extraction=%.3fs", extraction_elapsed)
        logger.info("Timing: sql_execution_total=%.3fs", total_elapsed)
        logger.info(
            "SQL execute done: rows=%d columns=%d too_many=%s insight_rows=%d overflow=%s",
            len(rows),
            len(columns),
            too_many,
            len(insight_rows),
            overflowed_insight,
        )
        return {
            "sql_error": None,
            "error": None,
            "columns": columns,
            "row_count": len(rows),
            "too_many_rows": too_many,
            "overflowed_insight": overflowed_insight,
            "rows_insight": insight_rows,
            "_neighbor_future": neighbor_future,
            **({"rows": rows_payload} if rows_payload or not is_forecast_query else {}),
        }

    def format_results_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        rows = state.get("rows", [])
        if not rows:
            summary = "No rows returned."
        elif state.get("too_many_rows"):
            # row_count is what the warehouse returned; `rows` is only the display slice.
            total = state.get("row_count") or len(rows)
            summary = f"Showing {len(rows)} of {total} rows."
        else:
            summary = f"Returned {len(rows)} rows."
        logger.info("Result summary: %s", summary)
        return _with_timing(
            state,
            "result_formatting",
            started_at,
            {"result_summary": summary},
        )

    def _refresh_user_profile(email: str) -> None:
        """Rebuild a user's profile summary from their history. Runs off the
        request path (thread pool); failures are non-fatal."""
        if not settings.user_profile_enabled or not (email or "").strip():
            return
        try:
            interactions = user_profile_store.recent_interactions(email, settings.user_profile_history_limit)
            if not interactions:
                return
            signals = build_profile_signals(interactions)
            count = user_profile_store.query_count(email)
            questions_text = "\n".join(f"- {q}" for q in signals.get("recent_questions", [])) or "(none)"
            columns_text = ", ".join(signals.get("top_columns", [])) or "(none)"
            summary = ""
            try:
                messages = user_profile_prompt.format_messages(questions=questions_text, columns=columns_text)
                response = fast_llm.invoke(messages)
                content = response.content if hasattr(response, "content") else str(response)
                data = extract_json(content)
                if isinstance(data, dict):
                    summary = str(data.get("summary") or "").strip()
            except Exception:
                logger.exception("User profile summary generation failed: email=%s", email)
            user_profile_store.upsert(email, summary, count, signals)
            logger.info(
                "User profile refreshed: email=%s count=%d summary=%s",
                email,
                count,
                _preview(summary, 160),
            )
        except Exception:
            logger.exception("User profile refresh failed: email=%s", email)

    def generate_answer_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        rows = state.get("rows", [])
        columns = state.get("columns", []) or (list(rows[0].keys()) if rows else [])
        summary = state.get("result_summary", "")
        # The deterministic answer builder assumes rows in the hardcoded template's exact
        # PRODUCT_GROUP/PRODUCT_FOCUS/SOLD_TO_CUSTOMER/REVENUE shape. That shape now only exists
        # when recommendation_fallback_sql actually ran (see generate_sql); recommendation-intent
        # questions answered via the normal flexible SQL path have an arbitrary column shape and
        # must fall through to the same LLM-based answer generation as data_query below.
        if state.get("intent") == "recommendation" and state.get("recommendation_fallback_attempted"):
            content = _build_recommendation_answer(
                rows=rows,
                company_name=state.get("company_name") or "the selected company",
                recommendation_years=state.get("recommendation_years") or RECOMMENDATION_DEFAULT_YEARS,
            )
            content = _enforce_reporting_tone(content)
            logger.info("Answer generated (deterministic recommendation): %s", _preview(content, 300))
            return _with_timing(
                state,
                "insight_generation",
                started_at,
                {"answer": content},
            )
        if _is_effectively_empty_result(rows):
            logger.info("Answer skipped: no rows returned (or single all-null aggregate row)")
            # Filter literals that don't correspond to real data are now caught earlier
            # as a clarification (see filter_value_resolver's unresolvable-literal
            # check), so a genuinely empty result reaching this point usually means the
            # query ran correctly and nothing in the data satisfies the specific
            # condition asked about -- e.g. "which X declined" when everything actually
            # grew. Framing that as a query failure ("I don't have an answer") reads as
            # a system error when it is itself the answer.
            content = (
                "No rows matched this specific condition — the query ran correctly, but nothing in the "
                "available data satisfies what was asked (for example, if you asked what declined, this can "
                "mean everything actually grew or held steady instead). If you expected a result, try the "
                "opposite direction, a different time window, or naming a specific entity."
            )
            return _with_timing(
                state,
                "insight_generation",
                started_at,
                {"answer": content},
            )
        # Prefer the wide slice; fall back to the display rows for paths that never
        # ran SQL (e.g. history-backed answers).
        insight_rows = state.get("rows_insight") or rows
        payload, aggregated = _build_insight_payload(
            insight_rows,
            columns,
            settings.insight_char_budget,
            settings.insight_edge_rows,
        )
        logger.info(
            "Insight payload: rows=%d chars=%d aggregated=%s budget=%d",
            len(insight_rows),
            len(payload),
            aggregated,
            settings.insight_char_budget,
        )
        neighbor_payload = "[]"
        neighbor_future: Future | None = state.get("_neighbor_future")
        primary_is_rich = len(rows) >= 6 and len(columns) >= 3
        if neighbor_future is not None and primary_is_rich:
            logger.info(
                "Neighbor fetch skipped: primary result is rich (rows=%d cols=%d)",
                len(rows),
                len(columns),
            )
            neighbor_future.cancel()
            neighbor_future = None
        if neighbor_future is not None and rows:
            wait_started = time.perf_counter()
            try:
                neighbor_rows = neighbor_future.result(timeout=NEIGHBOR_TIMEOUT_SECS)
                neighbor_payload = json.dumps(neighbor_rows, ensure_ascii=True, default=str)
                logger.info(
                    "Timing: neighbor_wait=%.3fs rows=%d",
                    max(0.0, time.perf_counter() - wait_started),
                    len(neighbor_rows),
                )
            except Exception as exc:
                logger.warning("Neighbor fetch failed/timeout (non-fatal): %s", exc)
                neighbor_future.cancel()
        user_context = ""
        if settings.user_profile_enabled:
            user_context = user_profile_store.get_summary(state.get("user_email"))
        messages = answer_prompt.format_messages(
            question=state["question"],
            sql=state.get("sql", ""),
            assumptions=state.get("sql_assumptions") or "None",
            summary=summary,
            rows=payload,
            schema_context=state.get("schema_context", "") or schema_context_full,
            neighbor_rows=neighbor_payload,
            user_context=user_context or "None",
        )
        response = answer_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        content = _enforce_reporting_tone(content)
        logger.info("Answer generated: %s", _preview(content, 300))
        return _with_timing(
            state,
            "insight_generation",
            started_at,
            # _debug_neighbor_payload/_debug_insight_payload are observability-only
            # (not in ChatResponse, never reach the frontend/API) -- let eval/debug
            # tooling see exactly what "Rows"/"Neighbor Context Rows" the answer was
            # grounded on, including any computed aggregates_over_all_rows summary
            # stats when the result set was too large to send verbatim.
            {"answer": content, "_debug_neighbor_payload": neighbor_payload, "_debug_insight_payload": payload},
        )

    def forecast_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        if not settings.forecast_enabled:
            return _with_timing(
                state,
                "forecast_generation",
                started_at,
                {
                    "error": "Forecasting is disabled by configuration.",
                },
            )
        rows = state.get("rows", [])
        columns = state.get("columns", [])
        sql_text = state.get("sql")

        # Agentic retry: if forecast SQL returned no rows, re-run the full schema-driven
        # forecast planning step with a no-rows feedback hint appended to the question.
        # The LLM re-reads the schema and picks the correct filter columns itself — no
        # column names are hardcoded here.
        if not rows and state.get("sql"):
            try:
                _base_question = _canonical_forecast_planner_question(state)
                _retry_question = (
                    _base_question
                    + "\n\n[System note: the previous SQL returned no rows. "
                    "Consult the schema to identify which column actually holds the entity value "
                    "in the filter and adjust the forecast plan accordingly.]"
                )
                _retry_plan_resp = _invoke_forecast_llm(sql_llm, forecast_plan_prompt.format_messages(
                    question=_retry_question,
                    forecast_metric=state.get("forecast_metric") or "",
                    hierarchy_filters=json.dumps(state.get("hierarchy_filters") or {}, ensure_ascii=True),
                    breakdown_column=state.get("breakdown_column") or "",
                    schema_context=state.get("schema_context", "") or schema_context_full,
                ))
                _retry_plan_data = extract_json(
                    _retry_plan_resp.content if hasattr(_retry_plan_resp, "content") else str(_retry_plan_resp)
                )
                if isinstance(_retry_plan_data, dict):
                    # Remap hierarchy_filters values to the new plan's filter_column keys.
                    # _build_where looks up values by key (e.g. hierarchy_filters.get("brand")),
                    # so if the LLM changed "company"→"brand" in filter_columns we must carry
                    # the value forward — otherwise the WHERE clause emits nothing for that entity.
                    _orig_filters = dict(state.get("hierarchy_filters") or {})
                    _plan_keys = set(
                        str(k).strip().lower()
                        for k in (_retry_plan_data.get("filter_columns") or {}).keys()
                    )
                    _orphaned = [k for k in _orig_filters if k not in _plan_keys]
                    _unmapped = [k for k in _plan_keys if k not in _orig_filters]
                    _retry_filters = dict(_orig_filters)
                    # Pair each new key with an orphaned original key and carry the value over.
                    for _new_k, _old_k in zip(_unmapped, _orphaned):
                        _retry_filters[_new_k] = _orig_filters[_old_k]
                        _retry_filters.pop(_old_k, None)

                    _retry_sql, _ = _build_forecast_training_sql(
                        schema_tables=schema_tables,
                        user_email=state.get("user_email") or "",
                        metric=state.get("forecast_metric") or "",
                        hierarchy_filters=_retry_filters,
                        breakdown_column=state.get("breakdown_column"),
                        forecast_plan=_retry_plan_data,
                    )
                    if _retry_sql and _retry_sql != state.get("sql", ""):
                        _fetch_limit = max(settings.max_rows * 50, 5000)
                        _cols, _raw = snowflake.execute(_retry_sql, _fetch_limit)
                        if _raw:
                            columns = _cols
                            rows = _rows_to_dicts(_cols, _raw)
                            sql_text = _retry_sql
                            logger.info("Forecast schema-replanned retry succeeded: rows=%d", len(rows))
            except Exception as _retry_exc:
                logger.warning("Forecast schema-replanned retry skipped: %s", _retry_exc)

        horizon = int(state.get("forecast_horizon_years") or settings.forecast_horizon_years)
        policy = dict((state.get("forecast_contract") or {}).get("policy") or {})
        result = forecast_engine.run(rows, horizon, policy=policy)
        payload = result.model_dump()
        breakdown_column = state.get("breakdown_column")
        if breakdown_column and rows and breakdown_column in rows[0]:
            max_groups = int(policy.get("max_groups", 25)) if policy else 25
            breakdown_rows = forecast_engine.run_grouped(
                rows,
                breakdown_column,
                horizon,
                target_fys=payload.get("forecast_fys") or None,
                max_groups=max(1, min(200, max_groups)),
                policy=policy,
            )
            payload["breakdown"] = breakdown_rows
            reconciled_points = _reconcile_forecast_points_from_breakdown(
                payload.get("forecast_fys") or [],
                breakdown_rows,
            )
            if reconciled_points:
                payload["forecast_points"] = reconciled_points
                metadata = dict(payload.get("model_metadata") or {})
                metadata["overall_source"] = "sum_of_breakdown"
                payload["model_metadata"] = metadata
        logger.info(
            "Forecast generated: metric=%s train_end=%s horizon=%s points=%d",
            state.get("forecast_metric") or "",
            payload.get("training_end_fy"),
            len(payload.get("forecast_fys") or []),
            len(payload.get("forecast_points") or []),
        )
        return _with_timing(
            state,
            "forecast_generation",
            started_at,
            {
                "forecast_result": payload,
                "is_forecast": True,
                "columns": columns,
                "rows": rows,
                "sql": sql_text,
            },
        )

    def generate_forecast_answer_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        forecast_payload = state.get("forecast_result") or {}
        if not forecast_payload.get("forecast_points"):
            note = forecast_payload.get("notes") or "Forecast could not be generated from the current data."
            return _with_timing(
                state,
                "forecast_answer_generation",
                started_at,
                {"answer": note},
            )
        summary = state.get("result_summary", "")
        messages = forecast_answer_prompt.format_messages(
            question=state["question"],
            metric=state.get("forecast_metric") or "",
            forecast_json=json.dumps(forecast_payload, ensure_ascii=True),
            summary=summary,
        )
        response = _invoke_forecast_llm(fast_llm, messages)
        content = response.content if hasattr(response, "content") else str(response)
        content = _enforce_reporting_tone(content)
        logger.info("Forecast answer generated: %s", _preview(content, 300))
        return _with_timing(
            state,
            "forecast_answer_generation",
            started_at,
            {"answer": content},
        )

    def chart_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        empty = ChartOptions(shape="none").model_dump()
        if state.get("is_forecast"):
            logger.info("Chart skipped: forecast response")
            return _with_timing(state, "chart_generation", started_at, {"chart_options": empty})
        if state.get("from_history"):
            logger.info("Chart skipped: history answer")
            return _with_timing(state, "chart_generation", started_at, {"chart_options": empty})
        rows = state.get("rows", [])
        columns = state.get("columns", []) or (list(rows[0].keys()) if rows else [])
        if not rows or len(rows) <= 1:
            logger.info("Chart skipped: insufficient rows")
            return _with_timing(state, "chart_generation", started_at, {"chart_options": empty})

        # Deterministic presets first: they are the fallback whenever the model is
        # disabled, errors, or returns nothing renderable.
        options = _build_chart_options(rows, columns, state.get("question", ""))
        source = "deterministic"

        if settings.chart_llm_enabled:
            try:
                numeric = _numeric_columns(rows, columns)
                time_cols = [c for c in columns if _is_time_column(c)]
                distinct = {c: len({row.get(c) for row in rows}) for c in columns}
                messages = chart_selection_prompt.format_messages(
                    question=state.get("resolved_question") or state.get("question", ""),
                    columns=", ".join(columns),
                    time_columns=", ".join(time_cols) or "none",
                    numeric_columns=", ".join(numeric) or "none",
                    distinct_counts=json.dumps(distinct, ensure_ascii=True, default=str),
                    row_count=len(rows),
                    rows=json.dumps(rows[:CHART_SAMPLE_ROWS], ensure_ascii=True, default=str),
                )
                response = fast_llm.invoke(messages)
                content = response.content if hasattr(response, "content") else str(response)
                parsed = ChartSelection.model_validate(extract_json(content))
                picks = _validate_chart_picks(parsed.charts, rows, columns)
                if picks:
                    options = options.model_copy(
                        update={
                            "options": picks,
                            "default": picks[0].chart_type,
                            "x": picks[0].x or options.x,
                            "y": picks[0].y or options.y,
                            "series": picks[0].series,
                            "title": picks[0].title or options.title,
                        }
                    )
                    source = "llm"
                else:
                    logger.info("Chart selection: no valid LLM picks, using presets")
            except Exception as exc:
                logger.warning("Chart selection failed, using presets: %s", exc)

        payload = options.model_dump()
        logger.info(
            "Chart options: source=%s shape=%s default=%s options=%s",
            source,
            options.shape,
            options.default,
            [(o.chart_type, o.x, o.y, o.series) for o in options.options],
        )
        return _with_timing(
            state,
            "chart_generation",
            started_at,
            {"chart_options": payload},
        )

    def suggest_followups_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        rows = state.get("rows", [])
        if not rows:
            logger.info("Followups skipped: no rows")
            return _with_timing(
                state,
                "followup_suggestions_generation",
                started_at,
                {"followup_questions": []},
            )
        sample_limit = min(len(rows), settings.history_max_rows)
        sample = json.dumps(rows[:sample_limit], ensure_ascii=True)
        messages = followup_suggestions_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            summary=state.get("result_summary", ""),
            columns=", ".join(state.get("columns", [])),
            rows=sample,
        )
        response = fast_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        try:
            data = extract_json(content)
            parsed = FollowUpSuggestions.model_validate(data)
        except Exception:
            parsed = FollowUpSuggestions()
        cleaned = [q.strip() for q in parsed.questions if q and q.strip()]
        limited = cleaned[:5]
        logger.info("Followups suggested: %s", limited)
        return _with_timing(
            state,
            "followup_suggestions_generation",
            started_at,
            {"followup_questions": limited},
        )

    def follow_up_answer_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        session_id = state.get("session_id", "")
        history_text = _history_text(history_store, session_id, settings.history_max_turns)
        last_item = history_store.latest(session_id)
        rows = last_item.rows_sample if last_item and last_item.rows_sample else []
        columns = last_item.columns or (list(rows[0].keys()) if rows else [])
        forecast_context = last_item.forecast_context if last_item and last_item.forecast_context else {}
        sample_limit = min(len(rows), settings.history_max_rows)
        payload = json.dumps(rows[:sample_limit], ensure_ascii=True)
        logger.info("Followup answer: session=%s rows=%d", session_id, len(rows))
        messages = follow_up_prompt.format_messages(
            question=state["question"],
            history=history_text,
            rows=payload,
            forecast_context=json.dumps(forecast_context, ensure_ascii=True),
        )
        response = fast_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        content = _enforce_reporting_tone(content)
        logger.info("Followup answer result: %s", _preview(content, 280))
        return _with_timing(
            state,
            "followup_answer_generation",
            started_at,
            {
                "answer": content,
                "rows": rows,
                "columns": columns,
                "from_history": True,
            },
        )

    def refine_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        row_count = state.get("row_count", settings.max_rows + 1)
        logger.info("Refine triggered: row_count=%s", row_count)
        messages = refine_prompt.format_messages(
            question=state["question"],
            row_count=f">{settings.max_rows}" if row_count > settings.max_rows else str(row_count),
            max_rows=settings.max_rows,
            columns=", ".join(state.get("columns", [])),
        )
        response = fast_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        logger.info("Refine response: %s", _preview(content, 240))
        return _with_timing(
            state,
            "refine_generation",
            started_at,
            {"answer": content, "rows": [], "columns": []},
        )

    def non_data_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        messages = non_data_prompt.format_messages(question=state["question"])
        response = fast_llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        logger.info("Non-data response: %s", _preview(content, 240))
        return _with_timing(
            state,
            "non_data_response_generation",
            started_at,
            {"answer": content},
        )

    def restricted_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        category = state.get("restricted_category") or "schema_backend"
        content = _restricted_message(category)
        logger.info("Restricted response: category=%s", category)
        # Route goes straight to END with no rows/charts/followups, so returning
        # only the answer (like non_data) avoids emitting an empty table event.
        return _with_timing(
            state,
            "restricted_response_generation",
            started_at,
            {"answer": content},
        )

    def clarify_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        clarification = state.get("clarification_question")
        reason = state.get("sql_error") or "missing information"
        if not clarification:
            messages = clarify_prompt.format_messages(question=state["question"], reason=reason)
            response = fast_llm.invoke(messages)
            clarification = response.content if hasattr(response, "content") else str(response)
        logger.info("Clarification: %s", _preview(clarification, 240))
        return _with_timing(
            state,
            "clarification_generation",
            started_at,
            {"answer": clarification},
        )

    def error_node(state: GraphState) -> GraphState:
        error_msg = state.get("error") or state.get("sql_error") or "Unknown error"
        logger.error("Error node: %s", error_msg)
        # The raw database error stays in the log and in state["sql_error"]; users get a plain message.
        return {"answer": SQL_ERROR_USER_MESSAGE}

    def store_history_node(state: GraphState) -> GraphState:
        started_at = time.perf_counter()
        answer = state.get("answer")
        if answer:
            forecast_context = _compact_forecast_context(state.get("forecast_result"))
            if forecast_context:
                geo_pref = _forecast_geo_scope_preference(state.get("question"))
                if geo_pref:
                    forecast_context["geo_scope_preference"] = geo_pref
                    forecast_context["geo_scope_value"] = _extract_last_geo_token(state.get("question")) or ""
            history_store.append(
                state.get("session_id", ""),
                question=state["question"],
                answer=answer,
                sql=state.get("sql"),
                rows_sample=state.get("rows", []),
                summary=state.get("result_summary"),
                columns=state.get("columns", []),
                forecast_context=forecast_context,
            )
            try:
                sqlite_history.append(
                    session_id=state.get("session_id", ""),
                    email=state.get("user_email"),
                    question=state["question"],
                    answer=answer,
                    sql=state.get("sql"),
                    rows_sample=state.get("rows", []),
                    summary=state.get("result_summary"),
                    columns=state.get("columns", []),
                )
            except Exception:
                logger.exception("SQLite history store failed")
            logger.info("History stored: session=%s", state.get("session_id", ""))
            # Rebuild the user profile off the request path, every Nth interaction
            # (and once early so new users get a profile quickly).
            email = (state.get("user_email") or "").strip()
            if settings.user_profile_enabled and email:
                try:
                    count = user_profile_store.query_count(email)
                    every = max(1, settings.user_profile_refresh_every)
                    if count == 1 or count % every == 0:
                        # Bound to this step so the summary's LLM cost counts on this question.
                        _profile_executor.submit(
                            bind_to_current_step(_refresh_user_profile, kind=KIND_PROFILE_REFRESH), email
                        )
                except Exception:
                    logger.exception("User profile refresh scheduling failed")
        return _with_timing(state, "history_store", started_at, {})

    def route_intent(state: GraphState) -> str:
        intent = state.get("intent", "data_query")
        if intent == "follow_up" and _looks_like_forecast_question(state.get("question")):
            logger.info("Route: retrieve_context (forecast-like follow-up)")
            return "retrieve_context"
        if intent == "forecast":
            logger.info("Route: retrieve_context (forecast)")
            return "retrieve_context"
        if intent == "restricted":
            logger.info("Route: restricted")
            return "restricted"
        if intent == "non_data":
            logger.info("Route: non_data")
            return "non_data"
        if intent == "needs_clarification":
            logger.info("Route: clarify")
            return "clarify"
        if intent == "follow_up":
            # Default to retrieval: running a fresh query off the resolved question
            # is safer than answering from stale rows when the model omits an action.
            action = state.get("followup_action") or "retrieval"
            session_id = state.get("session_id", "")
            if action == "history" and history_store.history(session_id):
                logger.info("Route: follow_up_answer")
                return "follow_up_answer"
        logger.info("Route: retrieve_context")
        return "retrieve_context"

    def _should_try_recommendation_fallback(state: GraphState) -> bool:
        return (
            state.get("intent") == "recommendation"
            and not state.get("recommendation_fallback_attempted")
        )

    def route_validation(state: GraphState) -> str:
        if not state.get("sql_valid"):
            if state.get("sql_repair_attempted"):
                if _should_try_recommendation_fallback(state):
                    logger.info("Route: recommendation_fallback_sql (invalid SQL after repair)")
                    return "recommendation_fallback_sql"
                logger.info("Route: error (invalid SQL after repair)")
                return "error"
            logger.info("Route: repair_sql (invalid SQL)")
            return "repair_sql"
        logger.info("Route: execute_sql")
        return "execute_sql"

    def route_after_filter_resolution(state: GraphState) -> str:
        if state.get("intent") == "needs_clarification":
            logger.info("Route: clarify (filter ambiguity)")
            return "clarify"
        logger.info("Route: retrieve_context")
        return "retrieve_context"

    def route_after_sql_generation(state: GraphState) -> str:
        if state.get("intent") == "needs_clarification":
            logger.info("Route: clarify (filter literal ambiguity)")
            return "clarify"
        if state.get("no_data_reason"):
            logger.info("Route: clarify (no matching data in schema)")
            return "clarify"
        logger.info("Route: validate_sql")
        return "validate_sql"

    def route_after_repair(state: GraphState) -> str:
        if state.get("no_data_reason"):
            logger.info("Route: clarify (no matching data in schema, repair)")
            return "clarify"
        logger.info("Route: validate_sql")
        return "validate_sql"

    def route_after_execute(state: GraphState) -> str:
        if state.get("sql_error"):
            if state.get("sql_repair_attempted"):
                if _should_try_recommendation_fallback(state):
                    logger.info("Route: recommendation_fallback_sql (execute error after repair)")
                    return "recommendation_fallback_sql"
                logger.info("Route: error")
                return "error"
            logger.info("Route: repair_sql (execute error)")
            return "repair_sql"
        if state.get("intent") == "forecast":
            logger.info("Route: forecast")
            return "forecast"
        # Only bail out when the result overflowed even the insight fetch. Anything
        # smaller is now describable: it either fits the budget verbatim or gets exact
        # aggregates, so asking the user to narrow it would be a needless refusal.
        if state.get("overflowed_insight"):
            resolved = state.get("resolved_question") or state.get("question")
            if _can_summarize_large_result(resolved, state.get("sql")):
                logger.info("Route: format_results (large analytical result)")
                return "format_results"
            logger.info("Route: refine")
            return "refine"
        logger.info("Route: format_results")
        return "format_results"

    graph = StateGraph(GraphState)
    graph.add_node("classify_intent", track_node("classify_intent", classify_intent))
    graph.add_node("resolve_hierarchy_filters", track_node("resolve_hierarchy_filters", resolve_hierarchy_filters))
    graph.add_node("retrieve_context", track_node("retrieve_context", retrieve_context))
    graph.add_node("generate_sql", track_node("generate_sql", generate_sql))
    graph.add_node("repair_sql", track_node("repair_sql", repair_sql))
    graph.add_node("validate_sql", track_node("validate_sql", validate_sql_node))
    graph.add_node("recommendation_fallback_sql", track_node("recommendation_fallback_sql", recommendation_fallback_sql))
    graph.add_node("execute_sql", track_node("execute_sql", execute_sql_node))
    graph.add_node("format_results", track_node("format_results", format_results_node))
    graph.add_node("generate_answer", track_node("generate_answer", generate_answer_node))
    graph.add_node("forecast", track_node("forecast", forecast_node))
    graph.add_node("generate_forecast_answer", track_node("generate_forecast_answer", generate_forecast_answer_node))
    graph.add_node("suggest_followups", track_node("suggest_followups", suggest_followups_node))
    graph.add_node("chart", track_node("chart", chart_node))
    graph.add_node("non_data", track_node("non_data", non_data_node))
    graph.add_node("restricted", track_node("restricted", restricted_node))
    graph.add_node("clarify", track_node("clarify", clarify_node))
    graph.add_node("error", track_node("error", error_node))
    graph.add_node("store_history", track_node("store_history", store_history_node))
    graph.add_node("follow_up_answer", track_node("follow_up_answer", follow_up_answer_node))
    graph.add_node("refine", track_node("refine", refine_node))

    graph.set_entry_point("classify_intent")
    graph.add_conditional_edges("classify_intent", route_intent, {
        "restricted": "restricted",
        "non_data": "non_data",
        "clarify": "clarify",
        "follow_up_answer": "follow_up_answer",
        "retrieve_context": "resolve_hierarchy_filters",
    })
    graph.add_conditional_edges("resolve_hierarchy_filters", route_after_filter_resolution, {
        "clarify": "clarify",
        "retrieve_context": "retrieve_context",
    })
    graph.add_edge("retrieve_context", "generate_sql")
    graph.add_conditional_edges("generate_sql", route_after_sql_generation, {
        "clarify": "clarify",
        "validate_sql": "validate_sql",
    })
    graph.add_conditional_edges("repair_sql", route_after_repair, {
        "clarify": "clarify",
        "validate_sql": "validate_sql",
    })
    graph.add_conditional_edges("validate_sql", route_validation, {
        "repair_sql": "repair_sql",
        "execute_sql": "execute_sql",
        "recommendation_fallback_sql": "recommendation_fallback_sql",
        "error": "error",
    })
    graph.add_edge("recommendation_fallback_sql", "validate_sql")
    graph.add_conditional_edges("execute_sql", route_after_execute, {
        "repair_sql": "repair_sql",
        "recommendation_fallback_sql": "recommendation_fallback_sql",
        "error": "error",
        "refine": "refine",
        "forecast": "forecast",
        "format_results": "format_results",
    })
    graph.add_edge("format_results", "generate_answer")
    graph.add_edge("generate_answer", "suggest_followups")
    graph.add_edge("forecast", "generate_forecast_answer")
    graph.add_edge("generate_forecast_answer", "suggest_followups")
    graph.add_edge("suggest_followups", "chart")
    graph.add_edge("chart", "store_history")
    graph.add_edge("store_history", END)

    graph.add_edge("non_data", END)
    graph.add_edge("restricted", END)
    graph.add_edge("clarify", "store_history")
    graph.add_edge("error", END)
    graph.add_edge("follow_up_answer", "suggest_followups")
    graph.add_edge("refine", "store_history")

    return graph.compile()
