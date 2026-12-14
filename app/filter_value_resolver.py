from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any
import json
import logging
import re
import threading
import time

import redis
from langchain_core.messages import HumanMessage, SystemMessage

from .config import Settings
from .snowflake_client import SnowflakeClient
from .utils import extract_json


logger = logging.getLogger(__name__)
ALIAS_LLM_CANDIDATE_LIMIT = 300
ALIAS_LLM_MIN_CONFIDENCE = 0.9

FILTER_COLUMNS: tuple[str, ...] = (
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

# A literal is only moved to a different filter column when it matches that column at
# least this well. Deliberately strict: "msg" is an exact SBU value (1.0) but also a
# loose CUSTOMERNAME match (0.86 for 'MSG-APPLE -IRAQ'), and only the former should move.
COLUMN_REPAIR_MIN_CONFIDENCE = 0.95

# COUNTRYNAME and REGION_CLUSTER are deliberately seeded with overlapping geography
# aliases (see DEFAULT_FILTER_ALIASES: "uae"/"ksa" both resolve in each), so a country
# abbreviation like "ksa" or "uae" legitimately ties at confidence 1.0 in both columns
# during column repair. That is not a genuine cross-dimension ambiguity -- it is the
# same real-world place at two granularities -- so prefer the more specific column
# (COUNTRYNAME) instead of discarding the repair. Any tie involving a column outside
# this pair is left untouched, since that IS a genuine ambiguity worth not guessing at.
GEOGRAPHY_COLUMNS = frozenset({"COUNTRYNAME", "REGION_CLUSTER"})
GEOGRAPHY_TIE_PREFERENCE = "COUNTRYNAME"

# Columns whose cached value list is small enough to be reliably complete (tens to a
# few hundred values from a handful of real enum-like business dimensions), so "this
# literal matches nothing here or in any other column" is trustworthy signal rather
# than a cache-completeness artifact. CUSTOMERNAME (tens of thousands of values) and
# PRODUCT/PRODUCTGROUP are deliberately excluded: a miss there is as likely to be an
# incomplete cache as a genuinely invented value, so raising a clarification for those
# would create false alarms on legitimate long-tail values.
SMALL_ENUM_COLUMNS = frozenset({
    "SBU", "GTM_DESC", "SUBGTM_DESC", "REGION_CLUSTER",
    "CATEGORY", "COUNTRYNAME", "BUSINESSBRAND", "MISBUSINESSUNIT",
})
UNRESOLVED_SUGGESTION_LIMIT = 8
# Best-effort guessing for an unresolvable literal (see _flag_unresolvable_literal) only
# ever sees candidates that already FAILED filter_match_min_confidence, where string
# similarity is weak evidence: measured on real values, 'Infrastructure' -> 'Infra SW'
# scores 0.545 but unrelated 'ENTRUST' scores 0.476, 'INFRASTRUCTURE' ties 'NULL' with
# 'COMMERCIAL IT' at 0.222, and 'COMPUTE' ties ESG/MSG/TSG at 0.2. So only accept a guess
# that is both reasonably similar and clearly ahead of the runner-up; otherwise keep
# asking, rather than silently filtering on an arbitrary value.
BEST_EFFORT_GUESS_MIN_SCORE = 0.5
BEST_EFFORT_GUESS_MIN_MARGIN = 0.05
_PLACEHOLDER_FILTER_VALUES = frozenset({"null", "none", "unknown", "", "others", "other"})

FILTER_KEY_TO_COLUMN: dict[str, str] = {
    "category": "CATEGORY",
    "gtm": "GTM_DESC",
    "gtm_desc": "GTM_DESC",
    "subgtm": "SUBGTM_DESC",
    "subgtm_desc": "SUBGTM_DESC",
    "customer": "CUSTOMERNAME",
    "customername": "CUSTOMERNAME",
    "cluster": "REGION_CLUSTER",
    "region": "REGION_CLUSTER",
    "region_cluster": "REGION_CLUSTER",
    "country": "COUNTRYNAME",
    "countryname": "COUNTRYNAME",
    "brand": "BUSINESSBRAND",
    "businessbrand": "BUSINESSBRAND",
    "sbu": "SBU",
    "bu": "MISBUSINESSUNIT",
    "misbusinessunit": "MISBUSINESSUNIT",
    "productgroup": "PRODUCTGROUP",
    "product_group": "PRODUCTGROUP",
    "product": "PRODUCT",
}

COLUMN_TO_FILTER_KEY: dict[str, str] = {
    "CATEGORY": "category",
    "GTM_DESC": "gtm",
    "SUBGTM_DESC": "subgtm",
    "CUSTOMERNAME": "customer",
    "REGION_CLUSTER": "cluster",
    "COUNTRYNAME": "country",
    "BUSINESSBRAND": "brand",
    "SBU": "sbu",
    "MISBUSINESSUNIT": "bu",
    "PRODUCTGROUP": "productgroup",
    "PRODUCT": "product",
}


DEFAULT_FILTER_ALIASES: dict[str, dict[str, str]] = {
    "COUNTRYNAME": {
        "uae": "UTD.ARAB EMIR.",
        "united arab emirates": "UTD.ARAB EMIR.",
    },
    "REGION_CLUSTER": {
        "uae": "UAE",
        "united arab emirates": "UAE",
        "ksa": "SAUDI",
        "saudi arabia": "SAUDI",
    },
    # Everyday product words users type vs. the real CATEGORY values. Column-scoped, so they
    # only apply when a filter targets CATEGORY. ("cloud" has no CATEGORY value at all; cloud
    # products are PRODUCTGROUP values - see the schema descriptions.)
    "CATEGORY": {
        "security": "Sec SW",
        "security software": "Sec SW",
        "infrastructure": "Infra SW",
        "infrastructure software": "Infra SW",
    },
}


@dataclass(frozen=True)
class FilterMatch:
    key: str
    column: str
    input_value: str
    matched_value: str
    confidence: float
    # Where this match came from: a real value in the column's own value list
    # ("value_list"), a cached alias ("alias"), or a one-off LLM guess that gets
    # cached as an alias right after ("llm_alias"). Alias/LLM sources are
    # confidence 1.0 by construction, so column-repair logic needs this to avoid
    # letting a single bad alias in an unrelated column outweigh a genuine
    # value-list hit - see _repaired_column_literal.
    source: str = "value_list"


@dataclass(frozen=True)
class FilterAmbiguity:
    key: str
    column: str
    input_value: str
    options: tuple[FilterMatch, ...]


def _normalize_for_match(value: str) -> str:
    text = value.casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _typed_phrase_for_literal(question: str | None, value: str) -> str | None:
    """Recover the (possibly shorter) phrase the user actually typed for a literal.

    The SQL-generation model often expands a short phrase straight to one specific
    real value ("smart talk" -> "SMART TALK ELECTRONICS LLC") without ever leaving
    the short phrase in the SQL for canonicalization to see. That value is a clean
    exact match against the column's own value list, so it looks unambiguous even
    when the phrase the user actually typed also fits another value equally well
    ("SMART TALK TELECOM FZCO"). Shrinking the value word-by-word until a prefix
    appears verbatim in the question recovers that original phrase so it can be
    re-checked for ambiguity against the full candidate list.

    Returns None when the user typed the literal's full value themselves (nothing
    to recover) or when no meaningful overlap with the question is found.
    """
    q_norm = _normalize_for_match(question or "")
    value_norm = _normalize_for_match(value)
    if not q_norm or not value_norm:
        return None
    padded_q = f" {q_norm} "
    if f" {value_norm} " in padded_q:
        return None
    words = value.split()
    for end in range(len(words) - 1, 0, -1):
        prefix = " ".join(words[:end])
        prefix_norm = _normalize_for_match(prefix)
        if prefix_norm and f" {prefix_norm} " in padded_q:
            return prefix
    return None


def _score_candidate(raw: str, candidate: str) -> float:
    left = _normalize_for_match(raw)
    right = _normalize_for_match(candidate)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if left in right:
        return max(0.86, len(left) / max(len(right), 1))
    if right in left:
        return max(0.82, len(right) / max(len(left), 1))
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    overlap = len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)
    ratio = SequenceMatcher(None, left, right).ratio()
    return max(ratio, overlap)


class _FilterCacheStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self._key = settings.filter_cache_redis_key
        logger.info("Filter value cache using Redis key: %s", self._key)

    def _values_key(self, column: str) -> str:
        return f"{self._key}:values:{column}"

    def load(self) -> dict[str, Any] | None:
        try:
            metadata = self._redis.hgetall(self._key)
        except Exception as exc:
            logger.warning("Could not read filter cache Redis key %s: %s", self._key, exc)
            return None
        if not metadata:
            return None
        values: dict[str, list[str]] = {}
        for column in FILTER_COLUMNS:
            try:
                values[column] = [
                    str(item)
                    for item in self._redis.lrange(self._values_key(column), 0, -1)
                    if str(item).strip()
                ]
            except Exception as exc:
                logger.warning("Could not read filter cache Redis values for %s: %s", column, exc)
                values[column] = []
        return {
            "epoch": int(metadata.get("epoch") or 0),
            "updated_at": metadata.get("updated_at", ""),
            "user_email": metadata.get("user_email", ""),
            "values": values,
        }

    def save(self, payload: dict[str, Any]) -> None:
        values = payload.get("values") if isinstance(payload.get("values"), dict) else {}
        try:
            pipe = self._redis.pipeline()
            pipe.hset(
                self._key,
                mapping={
                    "epoch": str(int(payload.get("epoch") or time.time())),
                    "updated_at": str(payload.get("updated_at") or int(time.time())),
                    "user_email": str(payload.get("user_email") or ""),
                },
            )
            for column in FILTER_COLUMNS:
                key = self._values_key(column)
                pipe.delete(key)
                cleaned = [
                    str(item)
                    for item in values.get(column, [])
                    if str(item).strip()
                ]
                if cleaned:
                    pipe.rpush(key, *cleaned)
            pipe.execute()
        except Exception as exc:
            logger.warning("Could not write filter cache Redis key %s: %s", self._key, exc)
            raise


class _FilterAliasStore:
    def __init__(self, settings: Settings) -> None:
        self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self._key = settings.filter_alias_redis_key
        self._seed_defaults()

    def _column_key(self, column: str) -> str:
        return f"{self._key}:{column}"

    def _seed_defaults(self) -> None:
        try:
            pipe = self._redis.pipeline()
            for column, aliases in DEFAULT_FILTER_ALIASES.items():
                key = self._column_key(column)
                for raw, target in aliases.items():
                    pipe.hsetnx(key, _normalize_for_match(raw), target)
            pipe.execute()
        except Exception as exc:
            logger.warning("Could not seed filter aliases in Redis key %s: %s", self._key, exc)

    def load(self) -> dict[str, dict[str, str]]:
        aliases: dict[str, dict[str, str]] = {}
        columns = set(FILTER_COLUMNS) | set(DEFAULT_FILTER_ALIASES)
        try:
            for column in columns:
                values = self._redis.hgetall(self._column_key(column))
                if values:
                    aliases[column] = {
                        _normalize_for_match(str(raw)): str(target).strip()
                        for raw, target in values.items()
                        if str(raw or "").strip() and str(target or "").strip()
                    }
        except Exception as exc:
            logger.warning("Could not read filter alias Redis key %s: %s", self._key, exc)
            return {}
        return aliases

    def save_alias(self, column: str, raw_value: str, matched_value: str) -> None:
        column_name = (column or "").strip().upper()
        raw_key = _normalize_for_match(raw_value)
        target = str(matched_value or "").strip()
        if column_name not in FILTER_COLUMNS or not raw_key or not target:
            return
        try:
            self._redis.hset(self._column_key(column_name), raw_key, target)
        except Exception as exc:
            logger.warning(
                "Could not write filter alias Redis key %s for %s=%s: %s",
                self._key,
                column_name,
                raw_value,
                exc,
            )


class FilterValueResolver:
    def __init__(
        self,
        settings: Settings,
        snowflake: SnowflakeClient,
        schema_tables: list[dict[str, Any]],
        alias_llm: Any | None = None,
    ) -> None:
        self._settings = settings
        self._snowflake = snowflake
        self._schema_tables = schema_tables
        self._store = _FilterCacheStore(settings)
        self._aliases = _FilterAliasStore(settings)
        self._alias_llm = alias_llm
        self._lock = threading.RLock()
        self._table_names_by_column = self._build_table_index(schema_tables)

    @staticmethod
    def _build_table_index(schema_tables: list[dict[str, Any]]) -> dict[str, list[str]]:
        table_names_by_column: dict[str, list[str]] = {column: [] for column in FILTER_COLUMNS}
        for table in schema_tables:
            table_name = str(table.get("table") or table.get("name") or "").strip()
            if not table_name:
                continue
            columns = {
                str(col.get("name") or "").strip().upper()
                for col in (table.get("columns") or [])
                if str(col.get("name") or "").strip()
            }
            for column in FILTER_COLUMNS:
                if column in columns:
                    table_names_by_column[column].append(table_name)
        preferred = ("VW_GENAI_REVENUE_SUMMARY", "VW_GENAI_NWC_SUMMARY")
        for column, table_names in table_names_by_column.items():
            table_names.sort(
                key=lambda name: next(
                    (idx for idx, token in enumerate(preferred) if name.upper().endswith(token)),
                    len(preferred),
                )
            )
        return table_names_by_column

    def refresh(self, user_email: str | None = None) -> dict[str, Any]:
        with self._lock:
            values: dict[str, list[str]] = {}
            for column in FILTER_COLUMNS:
                values[column] = self._fetch_column_values(column, user_email=user_email)
            payload = {"epoch": int(time.time()), "user_email": user_email or "", "values": values}
            self._store.save(payload)
            logger.info("Filter value cache refreshed for %d columns", len(values))
            return payload

    def _fetch_column_values(self, column: str, user_email: str | None = None) -> list[str]:
        table_names = (self._table_names_by_column.get(column) or [])[:2]
        if not table_names:
            return []
        try:
            email_text = (user_email or "").strip()
            if email_text:
                values: list[str] = []
                seen_values: set[str] = set()
                for table_name in table_names:
                    for value in self._snowflake.fetch_distinct_column_values_for_email(
                        table_name,
                        column,
                        email_text,
                        max_rows=self._settings.filter_cache_max_values_per_column,
                    ):
                        key = value.casefold()
                        if key not in seen_values:
                            seen_values.add(key)
                            values.append(value)
                return sorted(values, key=str.casefold)
            return self._snowflake.fetch_distinct_column_values(
                table_names,
                column,
                max_rows=self._settings.filter_cache_max_values_per_column,
            )
        except Exception as exc:
            logger.warning("Filter value refresh failed for %s: %s", column, exc)
            return []

    def get_payload(self) -> dict[str, Any]:
        payload = self._store.load()
        if payload and isinstance(payload.get("values"), dict):
            return payload
        return self.refresh(user_email=self._settings.filter_cache_refresh_user_email or None)

    def get_column_values(self, column: str) -> list[str]:
        column_name = (column or "").strip().upper()
        if column_name not in FILTER_COLUMNS:
            return []
        payload = self._store.load()
        values_by_column = payload.get("values") if isinstance(payload, dict) else None
        if isinstance(values_by_column, dict):
            values = values_by_column.get(column_name)
            if isinstance(values, list) and values:
                return [str(item) for item in values if str(item).strip()]

        with self._lock:
            payload = self._store.load() or {"epoch": int(time.time()), "values": {}}
            values_by_column = payload.setdefault("values", {})
            values = values_by_column.get(column_name)
            if isinstance(values, list) and values:
                return [str(item) for item in values if str(item).strip()]
            values = self._fetch_column_values(
                column_name,
                user_email=self._settings.filter_cache_refresh_user_email or None,
            )
            values_by_column[column_name] = values
            payload["epoch"] = int(payload.get("epoch") or time.time())
            self._store.save(payload)
            logger.info("Filter value cache populated for %s (%d values)", column_name, len(values))
            return values

    def resolve_filters(self, filters: dict[str, str]) -> tuple[dict[str, str], list[FilterMatch]]:
        resolved, matches, _ = self.resolve_filters_with_ambiguity(filters)
        return resolved, matches

    def resolve_filters_with_ambiguity(
        self,
        filters: dict[str, str],
        *,
        allow_ambiguity: bool = True,
    ) -> tuple[dict[str, str], list[FilterMatch], list[FilterAmbiguity]]:
        if not filters:
            return {}, [], []
        resolved: dict[str, str] = {}
        matches: list[FilterMatch] = []
        ambiguities: list[FilterAmbiguity] = []

        for raw_key, raw_value in filters.items():
            key = str(raw_key or "").strip().lower()
            column = FILTER_KEY_TO_COLUMN.get(key)
            if not column:
                resolved[raw_key] = raw_value
                continue
            output_key = COLUMN_TO_FILTER_KEY[column]
            parts = _split_user_values(str(raw_value or ""))
            resolved_values: list[str] = []
            for part in parts:
                candidates = self._candidate_values_for_raw(column, part)
                match, ambiguity = self._match_or_ambiguity(
                    output_key, column, part, candidates, allow_ambiguity=allow_ambiguity
                )
                if ambiguity is not None:
                    ambiguities.append(ambiguity)
                    continue
                if match is None:
                    resolved_values.append(part)
                    continue
                resolved_values.append(match.matched_value)
                matches.append(match)
            if resolved_values:
                resolved[output_key] = " | ".join(dict.fromkeys(resolved_values))
        return resolved, matches, ambiguities

    def resolve_literal(self, column: str, raw_value: str) -> FilterMatch | None:
        column_name = (column or "").strip().strip('"').upper()
        key = COLUMN_TO_FILTER_KEY.get(column_name)
        if not key:
            return None
        return self._best_match(key, column_name, raw_value, self._candidate_values_for_raw(column_name, raw_value))

    def resolve_literal_with_ambiguity(
        self, column: str, raw_value: str, *, allow_ambiguity: bool = True
    ) -> tuple[FilterMatch | None, FilterAmbiguity | None]:
        column_name = (column or "").strip().strip('"').upper()
        key = COLUMN_TO_FILTER_KEY.get(column_name)
        if not key:
            return None, None
        candidates = self._candidate_values_for_raw(column_name, raw_value)
        return self._match_or_ambiguity(key, column_name, raw_value, candidates, allow_ambiguity=allow_ambiguity)

    def _candidate_values_for_raw(self, column: str, raw_value: str) -> list[str]:
        cached = self.get_cached_column_values(column)
        if cached:
            return cached
        terms = _normalize_for_match(raw_value).split()
        table_names = (self._table_names_by_column.get(column) or [])[:2]
        try:
            values = self._snowflake.fetch_matching_column_values(
                table_names,
                column,
                terms,
                max_rows=500,
            )
        except Exception as exc:
            logger.warning("Targeted filter lookup failed for %s=%s: %s", column, raw_value, exc)
            return []
        if values:
            logger.info("Targeted filter lookup for %s returned %d candidates", column, len(values))
        return values

    def get_cached_column_values(self, column: str) -> list[str]:
        column_name = (column or "").strip().upper()
        payload = self._store.load()
        values_by_column = payload.get("values") if isinstance(payload, dict) else None
        if not isinstance(values_by_column, dict):
            return []
        values = values_by_column.get(column_name)
        if not isinstance(values, list):
            return []
        return [str(item) for item in values if str(item).strip()]

    def canonicalize_sql_filter_literals(
        self, sql: str, question: str | None = None, *, allow_ambiguity: bool = True
    ) -> tuple[str, list[FilterMatch], list[FilterAmbiguity]]:
        if not sql or not sql.strip():
            return sql, [], []

        matches: list[FilterMatch] = []
        ambiguities: list[FilterAmbiguity] = []
        columns_pattern = "|".join(re.escape(column) for column in FILTER_COLUMNS)

        def _canonicalized_literal(column: str, raw_sql_value: str) -> str | None:
            """Resolve one quoted SQL literal to its canonical DB value.

            Returns the SQL-escaped canonical value, or None when the literal has no
            confident match, is ambiguous (recorded in `ambiguities` instead), or
            already equals the DB value (so the caller leaves it as-is).
            """
            raw_value = raw_sql_value.replace("''", "'").strip()
            resolved, ambiguity = self.resolve_literal_with_ambiguity(
                column, raw_value, allow_ambiguity=allow_ambiguity
            )
            if ambiguity is not None:
                ambiguities.append(ambiguity)
                return None
            if resolved is None:
                return None
            # The model often expands a short phrase straight to one specific value
            # ("smart talk" -> "SMART TALK ELECTRONICS LLC") without leaving the short
            # phrase behind for the check above to see. That value is a clean exact
            # match on its own, so recover the phrase the user actually typed (if any)
            # and re-check that against the full candidate list.
            if question:
                typed_phrase = _typed_phrase_for_literal(question, resolved.matched_value)
                if typed_phrase is not None:
                    _, phrase_ambiguity = self.resolve_literal_with_ambiguity(
                        column, typed_phrase, allow_ambiguity=allow_ambiguity
                    )
                    if phrase_ambiguity is not None:
                        ambiguities.append(phrase_ambiguity)
                        return None
            if resolved.matched_value == raw_value:
                return None
            matches.append(resolved)
            return resolved.matched_value.replace("'", "''")

        # COLUMN = / ILIKE / LIKE 'value'
        eq_pattern = re.compile(
            rf"(?P<prefix>(?:UPPER\(\s*)?(?:\b[A-Za-z_][A-Za-z0-9_]*\.)?\"?(?P<column>{columns_pattern})\"?(?:\s*\))?\s+(?:=|ILIKE|LIKE)\s*)'(?P<value>(?:''|[^'])*)'",
            flags=re.IGNORECASE,
        )

        def _repaired_column_literal(column: str, raw_sql_value: str) -> tuple[str, str] | None:
            """Find the filter column a literal actually belongs to.

            The model sometimes picks a plausible but wrong column - "msg" as
            MISBUSINESSUNIT rather than SBU. The literal then matches nothing, the query
            still executes, and the user gets an empty answer with no indication anything
            went wrong. When the value is a high confidence match for exactly one other
            filter column, move it there. Ambiguous or weak matches are left untouched
            rather than guessed at.

            Alias/LLM-sourced matches are confidence 1.0 by construction, so a single bad
            alias (e.g. "msg" -> "MSI" wrongly cached for BUSINESSBRAND) can otherwise tie
            with a genuine value-list hit (e.g. "msg" -> "MSG" in SBU) and block the repair
            entirely. Value-list matches are grounded in real data, so they win outright;
            alias/LLM matches only compete among themselves when no value-list match exists.
            """
            raw_value = raw_sql_value.replace("''", "'").strip()
            if not raw_value:
                return None
            current = (column or "").strip().strip('"').upper()
            candidates = []
            for other in FILTER_COLUMNS:
                if other == current:
                    continue
                found = self.resolve_literal(other, raw_value)
                if found is not None and found.confidence >= COLUMN_REPAIR_MIN_CONFIDENCE:
                    candidates.append(found)
            if not candidates:
                return None
            grounded = [c for c in candidates if c.source == "value_list"]
            pool = grounded or candidates
            if len(pool) != 1:
                pool_columns = {c.column for c in pool}
                if pool_columns <= GEOGRAPHY_COLUMNS:
                    geo_pick = [c for c in pool if c.column == GEOGRAPHY_TIE_PREFERENCE]
                    if len(geo_pick) == 1:
                        pool = geo_pick
                if len(pool) != 1:
                    return None
            winner = pool[0]
            matches.append(winner)
            logger.info(
                "SQL filter column repair: %s '%s' -> %s '%s' (confidence %.2f, source=%s)",
                current,
                raw_value,
                winner.column,
                winner.matched_value,
                winner.confidence,
                winner.source,
            )
            return winner.column, winner.matched_value.replace("'", "''")

        def _flag_unresolvable_literal(column: str, raw_value: str) -> str | None:
            """A literal that matches no real value in its own column, and repairs to
            no other column either, would otherwise silently survive into the SQL and
            run a query that returns nothing -- the "SBU = 'New SBU'" failure mode
            (New SBU is not a real SBU value, or a country/brand/etc alias for one; the
            model invented it from the question text). For the small enum-like columns
            where the cache is reliably complete, raise this as an ambiguity so the
            graph asks the user instead of quietly answering "no data" for a filter
            that was never real. Large/open-ended columns (customer, product) are
            deliberately excluded -- see SMALL_ENUM_COLUMNS.

            When allow_ambiguity is False (the user already asked to use best-effort
            defaults for this turn), take the closest ranked candidate instead -- but
            only when it is a confident guess (see BEST_EFFORT_GUESS_MIN_SCORE/MARGIN);
            returns its SQL-escaped value so the caller can substitute it directly.
            A weak or tied guess still falls through to the clarification below.
            """
            current = (column or "").strip().strip('"').upper()
            if current not in SMALL_ENUM_COLUMNS or not raw_value:
                return None
            key = COLUMN_TO_FILTER_KEY.get(current, current.lower())
            candidates = self.get_cached_column_values(current)
            if not candidates:
                return None
            scored = sorted(
                ((c, _score_candidate(raw_value, c)) for c in candidates),
                key=lambda item: -item[1],
            )
            ranked = [c for c, _ in scored[:UNRESOLVED_SUGGESTION_LIMIT]]
            if not allow_ambiguity:
                best_guess, best_score = scored[0]
                runner_up_score = scored[1][1] if len(scored) > 1 else 0.0
                if (
                    best_score >= BEST_EFFORT_GUESS_MIN_SCORE
                    and best_score - runner_up_score >= BEST_EFFORT_GUESS_MIN_MARGIN
                    and best_guess.strip().lower() not in _PLACEHOLDER_FILTER_VALUES
                ):
                    matches.append(
                        FilterMatch(
                            key=key,
                            column=current,
                            input_value=raw_value,
                            matched_value=best_guess,
                            confidence=round(best_score, 4),
                        )
                    )
                    return best_guess.replace("'", "''")
                logger.info(
                    "Best-effort guess rejected for %s %r: best=%r score=%.3f runner_up=%.3f",
                    current, raw_value, best_guess, best_score, runner_up_score,
                )
            ambiguities.append(
                FilterAmbiguity(
                    key=key,
                    column=current,
                    input_value=raw_value,
                    options=tuple(
                        FilterMatch(key=key, column=current, input_value=raw_value, matched_value=c, confidence=0.0)
                        for c in ranked
                    ),
                )
            )
            return None

        def _replace_eq(match: re.Match[str]) -> str:
            column = match.group("column")
            raw_value = match.group("value").replace("''", "'").strip()
            new_column: str | None = None
            if self.resolve_literal(column, raw_value) is not None:
                escaped = _canonicalized_literal(column, match.group("value"))
                if escaped is None:
                    return match.group(0)
            else:
                repaired = _repaired_column_literal(column, match.group("value"))
                if repaired is None:
                    best_guess = _flag_unresolvable_literal(column, raw_value)
                    if best_guess is None:
                        return match.group(0)
                    escaped = best_guess
                else:
                    new_column, escaped = repaired
            prefix = match.group("prefix")
            upper_match = re.match(
                r"UPPER\(\s*(?P<expr>.*?)\s*\)\s*(?P<op>=|ILIKE|LIKE)\s*$",
                prefix,
                flags=re.IGNORECASE,
            )
            if upper_match:
                prefix = f"{upper_match.group('expr')} {upper_match.group('op')} "
            if new_column:
                prefix = re.sub(re.escape(column), new_column, prefix, count=1, flags=re.IGNORECASE)
            return f"{prefix}'{escaped}'"

        # COLUMN IN ('a', 'b', ...) - the LLM writes multi-value filters (e.g. two countries)
        # this way, and the '=' pattern above never sees them, so canonicalize each literal
        # inside the list too. Without this, human names like 'United Arab Emirates' survive
        # into the WHERE clause and match nothing against the real value 'UTD.ARAB EMIR.'.
        in_pattern = re.compile(
            rf"(?P<prefix>(?:UPPER\(\s*)?(?:\b[A-Za-z_][A-Za-z0-9_]*\.)?\"?(?P<column>{columns_pattern})\"?(?:\s*\))?\s+IN\s*\()(?P<body>[^)]*)(?P<suffix>\))",
            flags=re.IGNORECASE,
        )

        def _replace_in(match: re.Match[str]) -> str:
            column = match.group("column")

            def _replace_item(item: re.Match[str]) -> str:
                escaped = _canonicalized_literal(column, item.group("value"))
                if escaped is None:
                    # Best-effort turns only: an IN-list item that matches no real value
                    # gets the same guarded best guess as COLUMN = 'value' (otherwise e.g.
                    # CATEGORY IN ('Infrastructure', 'Sec SW') silently returns no rows).
                    # Normal turns keep the existing behaviour for IN lists unchanged.
                    if not allow_ambiguity:
                        raw_value = item.group("value").replace("''", "'").strip()
                        if self.resolve_literal(column, raw_value) is None:
                            best_guess = _flag_unresolvable_literal(column, raw_value)
                            if best_guess is not None:
                                return f"'{best_guess}'"
                    return item.group(0)
                return f"'{escaped}'"

            body = re.sub(r"'(?P<value>(?:''|[^'])*)'", _replace_item, match.group("body"))
            prefix = match.group("prefix")
            upper_match = re.match(
                r"UPPER\(\s*(?P<expr>.*?)\s*\)\s*IN\s*\(\s*$",
                prefix,
                flags=re.IGNORECASE,
            )
            if upper_match:
                prefix = f"{upper_match.group('expr')} IN ("
            return f"{prefix}{body}{match.group('suffix')}"

        canonical = eq_pattern.sub(_replace_eq, sql)
        canonical = in_pattern.sub(_replace_in, canonical)
        return canonical, matches, ambiguities

    def _best_match(self, key: str, column: str, raw_value: str, candidates: list[str]) -> FilterMatch | None:
        match, _ = self._match_or_ambiguity(key, column, raw_value, candidates, allow_ambiguity=False)
        return match

    def _alias_match(self, key: str, column: str, raw_value: str, candidates: list[str]) -> FilterMatch | None:
        aliases = self._aliases.load().get(column, {})
        target = aliases.get(_normalize_for_match(raw_value))
        if not target:
            return None
        candidate_by_normalized = {
            _normalize_for_match(candidate): candidate
            for candidate in candidates
        }
        matched_value = candidate_by_normalized.get(_normalize_for_match(target))
        if matched_value is None:
            matched_value = target
        return FilterMatch(
            key=key,
            column=column,
            input_value=raw_value,
            matched_value=matched_value,
            confidence=1.0,
            source="alias",
        )

    def _match_or_ambiguity(
        self,
        key: str,
        column: str,
        raw_value: str,
        candidates: list[str],
        allow_ambiguity: bool = True,
    ) -> tuple[FilterMatch | None, FilterAmbiguity | None]:
        if not raw_value.strip():
            return None, None
        alias_match = self._alias_match(key, column, raw_value, candidates)
        if alias_match is not None:
            return alias_match, None
        if not candidates:
            return None, None
        scored: list[FilterMatch] = []
        for candidate in candidates:
            score = _score_candidate(raw_value, candidate)
            if score >= self._settings.filter_match_min_confidence:
                scored.append(
                    FilterMatch(
                        key=key,
                        column=column,
                        input_value=raw_value,
                        matched_value=candidate,
                        confidence=round(score, 4),
                    )
                )
        if not scored:
            llm_match = self._llm_alias_match(key, column, raw_value, candidates)
            if llm_match is not None:
                return llm_match, None
            return None, None
        scored.sort(key=lambda item: (-item.confidence, item.matched_value))
        exact_matches = [
            item for item in scored
            if _normalize_for_match(item.input_value) == _normalize_for_match(item.matched_value)
        ]
        if exact_matches:
            return exact_matches[0], None
        best = scored[0]
        close_options = [
            item for item in scored
            if item.confidence >= best.confidence - 0.04
        ][:5]
        if allow_ambiguity and len(close_options) > 1:
            return None, FilterAmbiguity(
                key=key,
                column=column,
                input_value=raw_value,
                options=tuple(close_options),
            )
        return best, None

    def _llm_alias_match(
        self,
        key: str,
        column: str,
        raw_value: str,
        candidates: list[str],
    ) -> FilterMatch | None:
        if self._alias_llm is None or not candidates:
            return None
        candidate_list = self._rank_alias_candidates(raw_value, candidates)
        if not candidate_list:
            return None
        normalized_candidates = {
            _normalize_for_match(candidate): candidate
            for candidate in candidate_list
        }
        messages = [
            SystemMessage(
                content=(
                    "You map a user-entered filter value to one exact database value. "
                    "Return only JSON. The matched_value must be null or exactly one string "
                    "from the provided candidate_values list. Do not invent values."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {
                        "column": column,
                        "input_value": raw_value,
                        "candidate_values": candidate_list,
                        "response_schema": {
                            "matched_value": "exact candidate string or null",
                            "confidence": "number from 0 to 1",
                            "reason": "short explanation",
                        },
                    },
                    ensure_ascii=True,
                )
            ),
        ]
        try:
            response = self._alias_llm.invoke(messages)
            content = response.content if hasattr(response, "content") else str(response)
            parsed = extract_json(content)
        except Exception as exc:
            logger.warning("Filter alias LLM lookup failed for %s=%s: %s", column, raw_value, exc)
            return None

        matched_raw = str(parsed.get("matched_value") or "").strip()
        if not matched_raw:
            return None
        try:
            confidence = float(parsed.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        matched_value = normalized_candidates.get(_normalize_for_match(matched_raw))
        if matched_value is None:
            logger.warning(
                "Filter alias LLM returned value outside candidate list: %s=%s -> %s",
                column,
                raw_value,
                matched_raw,
            )
            return None
        if confidence < ALIAS_LLM_MIN_CONFIDENCE:
            logger.info(
                "Filter alias LLM match rejected below confidence threshold: %s=%s -> %s confidence=%.3f",
                column,
                raw_value,
                matched_value,
                confidence,
            )
            return None

        self._aliases.save_alias(column, raw_value, matched_value)
        logger.info(
            "Filter alias learned: %s '%s' -> '%s' confidence=%.3f",
            column,
            raw_value,
            matched_value,
            confidence,
        )
        return FilterMatch(
            key=key,
            column=column,
            input_value=raw_value,
            matched_value=matched_value,
            confidence=round(confidence, 4),
            source="llm_alias",
        )

    def _rank_alias_candidates(self, raw_value: str, candidates: list[str]) -> list[str]:
        unique: dict[str, str] = {}
        for candidate in candidates:
            text = str(candidate or "").strip()
            if text:
                unique.setdefault(_normalize_for_match(text), text)
        scored = [
            (_score_candidate(raw_value, candidate), candidate)
            for candidate in unique.values()
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [candidate for _, candidate in scored[:ALIAS_LLM_CANDIDATE_LIMIT]]


def _split_user_values(raw_value: str) -> list[str]:
    text = raw_value.strip()
    if not text:
        return []
    normalized = re.sub(r"\s*(?:\||,|&|\band\b)\s*", "|", text, flags=re.IGNORECASE)
    return [part.strip() for part in normalized.split("|") if part.strip()]
