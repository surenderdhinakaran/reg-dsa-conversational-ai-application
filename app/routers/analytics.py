"""Usage-analytics API: global filters, Overview, Cost & Tokens, Conversation Log, CSV export.

Mounted under API_PREFIX (default /api/chatbot), so routes live at
/api/chatbot/analytics/... Every route requires a valid chatbot JWT bearer
token (401 otherwise). Which users may open the usage dashboard is controlled
by the frontend, not by this API.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import StreamingResponse

from ..analytics import pricing, schemas
from ..analytics.conversation_queries import ConversationRepository
from ..analytics.queries import AnalyticsFilters, TopUserSort, clean_filter_value
from ..analytics.repricing import count_unpriced_steps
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
    model: Annotated[str | None, Query(description="Model name such as 'gemini-2.5-pro', or 'All'.")] = None,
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
    """Where current prices came from, and how many steps still wait for a price."""
    writer = get_default_writer()
    return schemas.PricingStatusResponse(
        **pricing.price_status(),
        unpriced_steps=count_unpriced_steps(repo._conn),
        telemetry=writer.status() if writer is not None else None,
    )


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
