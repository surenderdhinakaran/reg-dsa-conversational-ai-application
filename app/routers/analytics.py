"""Usage-analytics API: global filters, Overview, Cost & Tokens, Conversation Log, CSV export.

Mounted under API_PREFIX (default /api/chatbot), so routes live at
/api/chatbot/analytics/... Every route requires a valid chatbot JWT bearer
token (401 otherwise). Which users may open the usage dashboard is controlled
by the frontend, not by this API.

Routes that change prices (POST/PUT/DELETE under /analytics/pricing) also
require the caller's email to be listed in ANALYTICS_ADMIN_EMAILS (403
otherwise; disabled entirely when the list is empty).
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import StreamingResponse

from ..analytics import schemas
from ..analytics.db import connect_read_only
from ..analytics.pricing import registry, sync
from ..analytics.pricing.book import SOURCE_MANUAL, current_prices, normalize_model_name, price_status
from ..analytics.pricing.catalog import STATE_LAST_READ
from ..analytics.pricing.repricing import reprice_calls
from ..analytics.queries import AnalyticsQueries
from ..analytics.queries.base import AnalyticsFilters, clean_filter_value, local_today
from ..analytics.queries.conversations import ConversationRepository
from ..analytics.queries.overview import TopUserSort
from ..analytics.queries.pricing import current_price
from ..analytics.schema import ensure_analytics_schema
from ..analytics.writer import get_default_writer
from ..auth import get_current_user
from ..config import settings

DEFAULT_RANGE_DAYS = 30
MAX_RANGE_DAYS = 731
MAX_SEARCH_LENGTH = 200


router = APIRouter(
    prefix="/analytics",
    tags=["analytics"],
    dependencies=[Depends(get_current_user)],
)

_schema_ready: set[str] = set()
_schema_lock = threading.Lock()


def get_db_path() -> str:
    """Analytics database path, with the schema created once per process."""
    db_path = settings.chat_history_db
    with _schema_lock:
        if db_path not in _schema_ready:
            ensure_analytics_schema(db_path)
            _schema_ready.add(db_path)
    return db_path


DbPath = Annotated[str, Depends(get_db_path)]


def get_queries(db_path: DbPath) -> Iterator[AnalyticsQueries]:
    """Read-only queries over the analytics tables, on one connection for the request."""
    with closing(connect_read_only(db_path)) as conn:
        yield AnalyticsQueries.on(conn, settings.analytics_utc_offset_minutes)


Queries = Annotated[AnalyticsQueries, Depends(get_queries)]


def get_filters(
    q: Queries,
    start_date: Annotated[
        date | None, Query(description="Inclusive local date. Default: 29 days before end_date.")
    ] = None,
    end_date: Annotated[date | None, Query(description="Inclusive local date. Default: today.")] = None,
    department: Annotated[str | None, Query(description="Exact department, or 'All'.")] = None,
    work_country: Annotated[str | None, Query(description="Exact country, or 'All'.")] = None,
    model: Annotated[
        str | None, Query(description="Billed (answering) model such as 'gemini-2.5-pro', or 'All'.")
    ] = None,
    provider: Annotated[
        str | None, Query(description="Provider such as 'google', 'openai', 'aws_bedrock', or 'All'.")
    ] = None,
) -> AnalyticsFilters:
    end = end_date or local_today(q.utc_offset_minutes)
    start = start_date or end - timedelta(days=DEFAULT_RANGE_DAYS - 1)
    if start > end:
        raise HTTPException(422, "start_date must be on or before end_date")
    if (end - start).days + 1 > MAX_RANGE_DAYS:
        raise HTTPException(422, f"Date range is limited to {MAX_RANGE_DAYS} days")
    return AnalyticsFilters(
        start_date=start,
        end_date=end,
        department=clean_filter_value(department),
        work_country=clean_filter_value(work_country),
        model=clean_filter_value(model),
        provider=clean_filter_value(provider),
        utc_offset_minutes=q.utc_offset_minutes,
    )


Filters = Annotated[AnalyticsFilters, Depends(get_filters)]


Search = Annotated[
    str | None,
    Query(max_length=MAX_SEARCH_LENGTH, description="Matches user name, email or question text."),
]
QuickFilterParam = Annotated[schemas.QuickFilter, Query(description="'slow' means latency over 20 seconds.")]


def _clean_search(search: str | None) -> str | None:
    text = (search or "").strip()
    return text or None


# --------------------------------------------------------------------------- filters + Overview


@router.get("/filters", response_model=schemas.FiltersResponse)
def analytics_filters(q: Queries) -> schemas.FiltersResponse:
    return q.overview.filter_options()


@router.get("/overview/kpis", response_model=schemas.KpisResponse)
def overview_kpis(q: Queries, filters: Filters) -> schemas.KpisResponse:
    return q.overview.kpis(filters)


@router.get("/overview/trends", response_model=schemas.TrendsResponse)
def overview_trends(q: Queries, filters: Filters) -> schemas.TrendsResponse:
    return q.overview.trends(filters)


@router.get("/overview/breakdowns", response_model=schemas.BreakdownsResponse)
def overview_breakdowns(q: Queries, filters: Filters) -> schemas.BreakdownsResponse:
    return q.overview.breakdowns(filters)


@router.get("/overview/top-users", response_model=schemas.TopUsersResponse)
def overview_top_users(
    q: Queries,
    filters: Filters,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort_by: Annotated[TopUserSort, Query()] = "questions",
) -> schemas.TopUsersResponse:
    return q.overview.top_users(filters, page=page, page_size=page_size, sort_by=sort_by)


# --------------------------------------------------------------------------- Cost & Tokens


@router.get("/cost/kpis", response_model=schemas.CostKpisResponse)
def cost_kpis(q: Queries, filters: Filters) -> schemas.CostKpisResponse:
    return q.cost.cost_kpis(filters)


@router.get("/cost/trends", response_model=schemas.CostTrendsResponse)
def cost_trends(q: Queries, filters: Filters) -> schemas.CostTrendsResponse:
    return q.cost.cost_trends(filters)


@router.get("/cost/model-mix", response_model=schemas.ModelMixResponse)
def cost_model_mix(q: Queries, filters: Filters) -> schemas.ModelMixResponse:
    return q.cost.model_mix(filters)


@router.get("/cost/model-routing", response_model=schemas.ModelRoutingResponse)
def cost_model_routing(q: Queries, filters: Filters) -> schemas.ModelRoutingResponse:
    """Requested model vs the model that actually answered, with calls and cost per path."""
    return q.cost.model_routing(filters)


@router.get("/cost/pipeline-steps", response_model=schemas.PipelineStepsResponse)
def cost_pipeline_steps(q: Queries, filters: Filters) -> schemas.PipelineStepsResponse:
    return q.cost.pipeline_steps(filters)


@router.get("/cost/token-composition", response_model=schemas.TokenCompositionResponse)
def cost_token_composition(q: Queries, filters: Filters) -> schemas.TokenCompositionResponse:
    return q.cost.token_composition(filters)


@router.get("/cost/expensive-questions", response_model=schemas.ExpensiveQuestionsResponse)
def cost_expensive_questions(
    q: Queries,
    filters: Filters,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> schemas.ExpensiveQuestionsResponse:
    return q.cost.expensive_questions(filters, limit=limit)


# --------------------------------------------------------------------------- Conversation Log


@router.get("/conversations", response_model=schemas.ConversationsResponse)
def conversations(
    q: Queries,
    filters: Filters,
    search: Search = None,
    quick_filter: QuickFilterParam = "all",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 25,
) -> schemas.ConversationsResponse:
    return q.conversations.conversations(
        filters,
        search=_clean_search(search),
        quick_filter=quick_filter,
        page=page,
        page_size=page_size,
    )


@router.get("/conversations/{turn_id}", response_model=schemas.ConversationDetail)
def conversation_detail(
    turn_id: Annotated[str, Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")],
    q: Queries,
) -> schemas.ConversationDetail:
    detail = q.conversations.conversation_detail(turn_id)
    if detail is None:
        raise HTTPException(404, "Conversation not found")
    return detail


# --------------------------------------------------------------------------- health


def _catalog_freshness() -> dict[str, Any]:
    """Last successful catalog read by any worker, and whether prices are stale.

    Stale = automatic updates are on but no read succeeded in max(24h, 2x the refresh
    interval): costs still work, on the last known prices, until someone fixes the
    key or network (common on a client-controlled VM).
    """
    if not settings.pricing_catalog_enabled:
        return {}
    try:
        last = registry.get_state(settings.chat_history_db, STATE_LAST_READ)
    except sqlite3.Error:
        last = None
    stale_hours = max(24.0, 2 * settings.pricing_refresh_hours)
    stale = True
    if last:
        try:
            age = datetime.now(UTC) - datetime.fromisoformat(last)
            stale = age.total_seconds() > stale_hours * 3600
        except ValueError:
            stale = True
    return {"last_successful_read_at": last, "stale": stale, "stale_after_hours": stale_hours}


@router.get("/pricing/status", response_model=schemas.PricingStatusResponse)
def pricing_status(q: Queries) -> schemas.PricingStatusResponse:
    """Where current prices came from, and which models still wait for a price."""
    writer = get_default_writer()
    waiting = q.pricing.unpriced_models()
    status = price_status()
    catalog = {
        "enabled": settings.pricing_catalog_enabled,
        "services": settings.pricing_catalog_services,
        "refresh_hours": settings.pricing_refresh_hours,
        "last_success_at": status.get("catalog_fetched_at"),
        "last_error": status.get("last_error"),
        "next_refresh_at": status.get("next_refresh_at"),
        "last_price_stored_at": q.pricing.last_catalog_change(),
        **_catalog_freshness(),
    }
    return schemas.PricingStatusResponse(
        **status,
        catalog=catalog,
        unpriced_calls=sum(m["calls"] for m in waiting),
        unpriced_models=[schemas.UnpricedModel(**m) for m in waiting],
        unpriced_steps=q.pricing.count_unpriced_steps(),
        telemetry=writer.status() if writer is not None else None,
        **q.pricing.health(),
        held_catalog_prices=q.pricing.held_catalog_prices(),
        manual_prices_behind_catalog=q.pricing.manual_prices_behind_catalog(),
    )


# --------------------------------------------------------------------------- pricing admin


def require_pricing_admin(user: Annotated[dict[str, Any], Depends(get_current_user)]) -> str:
    """Email of a caller allowed to change prices (ANALYTICS_ADMIN_EMAILS)."""
    email = str(user.get("email") or user.get("sub") or "").strip().lower()
    admins = settings.analytics_admin_emails
    if not admins:
        raise HTTPException(403, "Price changes are disabled: set ANALYTICS_ADMIN_EMAILS to allow them")
    if email not in admins:
        raise HTTPException(403, "Only analytics admins can change prices")
    return email


Admin = Annotated[str, Depends(require_pricing_admin)]


def _reload_prices(db_path: str) -> None:
    """Reload this worker's price book now; other workers follow within PRICING_RELOAD_SECONDS."""
    default = sync.default_sync()
    if default is not None:
        default.sync_once(force=True)
    else:
        registry.load_price_book(db_path)


def _apply_registry_change(db_path: str) -> int:
    """Reload prices and price the calls that became priceable. Returns calls repriced."""
    _reload_prices(db_path)
    return reprice_calls(db_path)["calls"]


def _version(row: dict[str, Any]) -> schemas.PriceVersion:
    return schemas.PriceVersion(**{k: row.get(k) for k in schemas.PriceVersion.model_fields if k in row})


@router.get("/pricing/models", response_model=schemas.PricingModelsResponse)
def pricing_models(q: Queries) -> schemas.PricingModelsResponse:
    """Every model with a price (current rate, versions, usage) plus models still unpriced."""
    aliases = q.pricing.aliases()
    usage = q.pricing.usage_by_model()
    # One row per (model, provider): the same model name is priced differently on
    # Vertex AI (google_vertex) and the Gemini Developer API (google).
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for v in q.pricing.price_versions():
        by_key.setdefault((v["model"], v.get("provider") or ""), []).append(v)
    if not by_key:  # registry disabled: describe the in-memory book instead
        by_key = {(name, p.provider or ""): [] for name, p in current_prices().items()}
    for key in usage:  # models that answered calls, priced or not
        if key[0]:
            by_key.setdefault(key, [])
    rows = []
    for (model, provider), model_versions in sorted(by_key.items()):
        calls, cost, last = usage.get((model, provider), (0, 0.0, None))
        rows.append(
            schemas.PricedModelRow(
                model=model,
                provider=provider or None,
                aliases=sorted(a["alias"] for a in aliases if a["model"] == model),
                current_price=current_price(model, provider or None),  # None = no price now (see "unpriced")
                versions=len(model_versions),
                calls=calls,
                cost_usd=round(cost, 10),
                last_used=last,
            )
        )
    return schemas.PricingModelsResponse(
        models=rows, unpriced=[schemas.UnpricedModel(**m) for m in q.pricing.unpriced_models()]
    )


@router.get("/pricing/models/{model}/history", response_model=schemas.PriceHistoryResponse)
def pricing_model_history(
    model: Annotated[str, Path(min_length=1, max_length=200)], q: Queries
) -> schemas.PriceHistoryResponse:
    """All stored price versions of one model, newest first."""
    return schemas.PriceHistoryResponse(
        model=normalize_model_name(model),
        current_price=current_price(model),
        versions=[_version(r) for r in q.pricing.price_versions(model)],
    )


@router.post("/pricing/models", response_model=schemas.PriceCreatedResponse, status_code=201)
def pricing_add(body: schemas.PriceCreate, admin: Admin, db_path: DbPath) -> schemas.PriceCreatedResponse:
    """Add a price version. Applies to calls made from ``effective_from`` on; past unpriced calls are filled in."""
    try:
        row = registry.add_price(
            db_path, registry.PriceInput(**body.model_dump()), source=SOURCE_MANUAL, created_by=admin
        )
    except registry.PriceValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return schemas.PriceCreatedResponse(price=_version(row), repriced_calls=_apply_registry_change(db_path))


@router.put("/pricing/aliases/{alias}", response_model=schemas.AliasResponse)
def pricing_set_alias(
    alias: Annotated[str, Path(min_length=1, max_length=200)],
    body: schemas.AliasSet,
    admin: Admin,
    db_path: DbPath,
) -> schemas.AliasResponse:
    """Bill a model name (e.g. a new routed model id) at another model's price."""
    try:
        row = registry.set_alias(db_path, alias, body.model, created_by=admin, note=body.note)
    except registry.PriceValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return schemas.AliasResponse(**row, repriced_calls=_apply_registry_change(db_path))


@router.delete("/pricing/aliases/{alias}", status_code=204)
def pricing_delete_alias(
    alias: Annotated[str, Path(min_length=1, max_length=200)], admin: Admin, db_path: DbPath
) -> None:
    if not registry.delete_alias(db_path, alias):
        raise HTTPException(404, "Alias not found")
    _apply_registry_change(db_path)


def _utc_day_bounds(start: date | None, end: date | None) -> tuple[str | None, str | None]:
    """Inclusive local dates -> inclusive UTC ISO timestamps (first and last microsecond)."""
    offset = timedelta(minutes=settings.analytics_utc_offset_minutes)

    def midnight(day: date) -> datetime:
        return datetime.combine(day, datetime.min.time(), UTC) - offset

    return (
        midnight(start).isoformat() if start else None,
        (midnight(end + timedelta(days=1)) - timedelta(microseconds=1)).isoformat() if end else None,
    )


@router.post("/pricing/reprice", response_model=schemas.RepriceResponse)
def pricing_reprice(body: schemas.RepriceRequest, admin: Admin, db_path: DbPath) -> schemas.RepriceResponse:
    """Price unpriced calls now; with ``force``, recompute priced calls in a model/date range too."""
    if body.force and not (body.model or body.start_date or body.end_date):
        raise HTTPException(422, "force needs a model or a date range")
    if body.start_date and body.end_date and body.start_date > body.end_date:
        raise HTTPException(422, "start_date must be on or before end_date")
    start, end = _utc_day_bounds(body.start_date, body.end_date)
    default = sync.default_sync()
    if default is not None:
        default.sync_once(force=True)
    return schemas.RepriceResponse(**reprice_calls(db_path, model=body.model, start=start, end=end, force=body.force))


# --------------------------------------------------------------------------- CSV export

ReportType = Literal["conversations", "top-users", "daily-metrics"]


@router.get(
    "/export/{report_type}",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/csv": {}}, "description": "CSV file download."}},
)
def export_report(
    report_type: ReportType,
    filters: Filters,
    db_path: DbPath,
    search: Search = None,
    quick_filter: QuickFilterParam = "all",
) -> StreamingResponse:
    """Download a report as CSV. search and quick_filter apply to 'conversations' only."""
    search_text = _clean_search(search)

    def stream() -> Iterator[str]:
        # The response is streamed after this handler returns, so the generator
        # owns its own connection rather than borrowing the request-scoped one.
        with closing(connect_read_only(db_path)) as conn:
            repo = ConversationRepository(conn, filters.utc_offset_minutes)
            if report_type == "conversations":
                yield from repo.export_conversations(filters, search=search_text, quick_filter=quick_filter)
            elif report_type == "top-users":
                yield from repo.export_top_users(filters)
            else:
                yield from repo.export_daily_metrics(filters)

    filename = f"chatbot_{report_type}_{local_today(filters.utc_offset_minutes).isoformat()}.csv"
    return StreamingResponse(
        stream(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
