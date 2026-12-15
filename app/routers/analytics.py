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
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import StreamingResponse

from ..analytics import price_registry, pricing, schemas
from ..analytics.conversation_queries import ConversationRepository
from ..analytics.cost_queries import current_price
from ..analytics.queries import AnalyticsFilters, TopUserSort, clean_filter_value
from ..analytics.repricing import count_unpriced_steps, reprice_calls, unpriced_models
from ..analytics.store import ensure_analytics_schema, get_default_writer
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


def _open(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA query_only=ON")
    return conn


def get_repository(db_path: DbPath) -> Iterator[ConversationRepository]:
    """Read-only connection to the analytics tables for one request."""
    conn = _open(db_path)
    try:
        yield ConversationRepository(conn, settings.analytics_utc_offset_minutes)
    finally:
        conn.close()


Repo = Annotated[ConversationRepository, Depends(get_repository)]


def get_filters(
    repo: Repo,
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
    end = end_date or repo.local_today()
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
        utc_offset_minutes=repo.utc_offset_minutes,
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
def analytics_filters(repo: Repo) -> schemas.FiltersResponse:
    return repo.filter_options()


@router.get("/overview/kpis", response_model=schemas.KpisResponse)
def overview_kpis(repo: Repo, filters: Filters) -> schemas.KpisResponse:
    return repo.kpis(filters)


@router.get("/overview/trends", response_model=schemas.TrendsResponse)
def overview_trends(repo: Repo, filters: Filters) -> schemas.TrendsResponse:
    return repo.trends(filters)


@router.get("/overview/breakdowns", response_model=schemas.BreakdownsResponse)
def overview_breakdowns(repo: Repo, filters: Filters) -> schemas.BreakdownsResponse:
    return repo.breakdowns(filters)


@router.get("/overview/top-users", response_model=schemas.TopUsersResponse)
def overview_top_users(
    repo: Repo,
    filters: Filters,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    sort_by: Annotated[TopUserSort, Query()] = "questions",
) -> schemas.TopUsersResponse:
    return repo.top_users(filters, page=page, page_size=page_size, sort_by=sort_by)


# --------------------------------------------------------------------------- Cost & Tokens


@router.get("/cost/kpis", response_model=schemas.CostKpisResponse)
def cost_kpis(repo: Repo, filters: Filters) -> schemas.CostKpisResponse:
    return repo.cost_kpis(filters)


@router.get("/cost/trends", response_model=schemas.CostTrendsResponse)
def cost_trends(repo: Repo, filters: Filters) -> schemas.CostTrendsResponse:
    return repo.cost_trends(filters)


@router.get("/cost/model-mix", response_model=schemas.ModelMixResponse)
def cost_model_mix(repo: Repo, filters: Filters) -> schemas.ModelMixResponse:
    return repo.model_mix(filters)


@router.get("/cost/model-routing", response_model=schemas.ModelRoutingResponse)
def cost_model_routing(repo: Repo, filters: Filters) -> schemas.ModelRoutingResponse:
    """Requested model vs the model that actually answered, with calls and cost per path."""
    return repo.model_routing(filters)


@router.get("/cost/pipeline-steps", response_model=schemas.PipelineStepsResponse)
def cost_pipeline_steps(repo: Repo, filters: Filters) -> schemas.PipelineStepsResponse:
    return repo.pipeline_steps(filters)


@router.get("/cost/token-composition", response_model=schemas.TokenCompositionResponse)
def cost_token_composition(repo: Repo, filters: Filters) -> schemas.TokenCompositionResponse:
    return repo.token_composition(filters)


@router.get("/cost/expensive-questions", response_model=schemas.ExpensiveQuestionsResponse)
def cost_expensive_questions(
    repo: Repo,
    filters: Filters,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> schemas.ExpensiveQuestionsResponse:
    return repo.expensive_questions(filters, limit=limit)


# --------------------------------------------------------------------------- Conversation Log


@router.get("/conversations", response_model=schemas.ConversationsResponse)
def conversations(
    repo: Repo,
    filters: Filters,
    search: Search = None,
    quick_filter: QuickFilterParam = "all",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 25,
) -> schemas.ConversationsResponse:
    return repo.conversations(
        filters,
        search=_clean_search(search),
        quick_filter=quick_filter,
        page=page,
        page_size=page_size,
    )


@router.get("/conversations/{turn_id}", response_model=schemas.ConversationDetail)
def conversation_detail(
    turn_id: Annotated[str, Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")],
    repo: Repo,
) -> schemas.ConversationDetail:
    detail = repo.conversation_detail(turn_id)
    if detail is None:
        raise HTTPException(404, "Conversation not found")
    return detail


# --------------------------------------------------------------------------- health


@router.get("/pricing/status", response_model=schemas.PricingStatusResponse)
def pricing_status(repo: Repo) -> schemas.PricingStatusResponse:
    """Where current prices came from, and which models still wait for a price."""
    writer = get_default_writer()
    waiting = unpriced_models(repo._conn)
    status = pricing.price_status()
    last_change = repo._conn.execute(
        "SELECT MAX(created_at) FROM llm_model_prices WHERE source = 'catalog'"
    ).fetchone()
    catalog = {
        "enabled": settings.pricing_catalog_enabled,
        "services": settings.pricing_catalog_services,
        "refresh_hours": settings.pricing_refresh_hours,
        "last_success_at": status.get("catalog_fetched_at"),
        "last_error": status.get("last_error"),
        "next_refresh_at": status.get("next_refresh_at"),
        "last_price_stored_at": last_change[0] if last_change else None,
    }
    return schemas.PricingStatusResponse(
        **status,
        catalog=catalog,
        unpriced_calls=sum(m["calls"] for m in waiting),
        unpriced_models=[schemas.UnpricedModel(**m) for m in waiting],
        unpriced_steps=count_unpriced_steps(repo._conn),
        telemetry=writer.status() if writer is not None else None,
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


def _apply_registry_change(db_path: str) -> int:
    """Reload this worker's price book now and price calls that became priceable.

    Other workers pick the change up within PRICING_RELOAD_SECONDS.
    """
    sync = price_registry.default_sync()
    if sync is not None:
        sync.sync_once(force=True)
    else:
        price_registry.load_price_book(db_path)
    return reprice_calls(db_path)["calls"]


def _version(row: dict[str, Any]) -> schemas.PriceVersion:
    return schemas.PriceVersion(**{k: row.get(k) for k in schemas.PriceVersion.model_fields if k in row})


@router.get("/pricing/models", response_model=schemas.PricingModelsResponse)
def pricing_models(repo: Repo) -> schemas.PricingModelsResponse:
    """Every model with a price (current rate, versions, usage) plus models still unpriced."""
    conn = repo._conn
    versions = price_registry.list_prices(conn)
    aliases = price_registry.list_aliases(conn)
    # One row per (model, provider): the same model name is priced differently on
    # Vertex AI (google_vertex) and the Gemini Developer API (google).
    usage = {
        (r[0], r[1] or ""): (r[2], r[3] or 0.0, r[4])
        for r in conn.execute(
            "SELECT billed_model, provider, COUNT(*), SUM(cost_usd), MAX(created_at) "
            "FROM chatbot_llm_call_analytics GROUP BY billed_model, provider"
        )
    }
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for v in versions:
        by_key.setdefault((v["model"], v.get("provider") or ""), []).append(v)
    if not by_key:  # registry disabled: describe the in-memory book instead
        by_key = {(name, p.provider or ""): [] for name, p in pricing.current_prices().items()}
    for key in usage:  # models that answered calls, priced or not
        if key[0]:
            by_key.setdefault(key, [])
    rows = []
    for (model, provider), model_versions in sorted(by_key.items()):
        calls, cost, last = usage.get((model, provider), (0, 0.0, None))
        price = current_price(model, provider or None)  # None = no price now (see "unpriced")
        rows.append(
            schemas.PricedModelRow(
                model=model,
                provider=provider or None,
                aliases=sorted(a["alias"] for a in aliases if a["model"] == model),
                current_price=price,
                versions=len(model_versions),
                calls=calls,
                cost_usd=round(cost, 10),
                last_used=last,
            )
        )
    return schemas.PricingModelsResponse(
        models=rows, unpriced=[schemas.UnpricedModel(**m) for m in unpriced_models(conn)]
    )


@router.get("/pricing/models/{model}/history", response_model=schemas.PriceHistoryResponse)
def pricing_model_history(
    model: Annotated[str, Path(min_length=1, max_length=200)], repo: Repo
) -> schemas.PriceHistoryResponse:
    """All stored price versions of one model, newest first."""
    rows = price_registry.list_prices(repo._conn, model=model)
    return schemas.PriceHistoryResponse(
        model=pricing.normalize_model_name(model),
        current_price=current_price(model),
        versions=[_version(r) for r in rows],
    )


@router.post("/pricing/models", response_model=schemas.PriceCreatedResponse, status_code=201)
def pricing_add(body: schemas.PriceCreate, admin: Admin, db_path: DbPath) -> schemas.PriceCreatedResponse:
    """Add a price version. Applies to calls made from ``effective_from`` on; past unpriced calls are filled in."""
    try:
        row = price_registry.add_price(
            db_path,
            price_registry.PriceInput(**body.model_dump()),
            source=pricing.SOURCE_MANUAL,
            created_by=admin,
        )
    except price_registry.PriceValidationError as exc:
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
        row = price_registry.set_alias(db_path, alias, body.model, created_by=admin, note=body.note)
    except price_registry.PriceValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    return schemas.AliasResponse(**row, repriced_calls=_apply_registry_change(db_path))


@router.delete("/pricing/aliases/{alias}", status_code=204)
def pricing_delete_alias(
    alias: Annotated[str, Path(min_length=1, max_length=200)], admin: Admin, db_path: DbPath
) -> None:
    if not price_registry.delete_alias(db_path, alias):
        raise HTTPException(404, "Alias not found")
    _apply_registry_change(db_path)


@router.post("/pricing/reprice", response_model=schemas.RepriceResponse)
def pricing_reprice(body: schemas.RepriceRequest, admin: Admin, db_path: DbPath) -> schemas.RepriceResponse:
    """Price unpriced calls now; with ``force``, recompute priced calls in a model/date range too."""
    if body.force and not (body.model or body.start_date or body.end_date):
        raise HTTPException(422, "force needs a model or a date range")
    if body.start_date and body.end_date and body.start_date > body.end_date:
        raise HTTPException(422, "start_date must be on or before end_date")
    offset = timedelta(minutes=settings.analytics_utc_offset_minutes)
    start = (datetime.combine(body.start_date, datetime.min.time(), UTC) - offset).isoformat() if body.start_date else None
    end = (
        (datetime.combine(body.end_date + timedelta(days=1), datetime.min.time(), UTC) - offset - timedelta(microseconds=1)).isoformat()
        if body.end_date
        else None
    )
    sync = price_registry.default_sync()
    if sync is not None:
        sync.sync_once(force=True)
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
        conn = _open(db_path)
        try:
            repo = ConversationRepository(conn, filters.utc_offset_minutes)
            if report_type == "conversations":
                lines = repo.export_conversations(filters, search=search_text, quick_filter=quick_filter)
            elif report_type == "top-users":
                lines = repo.export_top_users(filters)
            else:
                lines = repo.export_daily_metrics(filters)
            yield from lines
        finally:
            conn.close()

    local_today = (datetime.now(UTC) + timedelta(minutes=filters.utc_offset_minutes)).date()
    filename = f"chatbot_{report_type}_{local_today.isoformat()}.csv"
    return StreamingResponse(
        stream(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
