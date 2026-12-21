from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional
import json
import logging
import os
import queue
import re
import threading
import time

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

logger = logging.getLogger(__name__)

from .analytics import employee_directory
from .analytics.pricing import catalog as price_catalog
from .analytics.pricing import sync as price_sync
from .analytics.schema import ensure_analytics_schema
from .analytics.store import set_turn_rating, settle_cache_storage
from .analytics.writer import close_default_writer, get_default_writer
from .azure_ad import AzureTokenError, verify_id_token
from .auth import create_access_token, get_current_user, get_current_user_for_refresh, lookup_user
from . import chat_jobs
from .config import settings
from .llm import delete_context_caches
from .filter_value_resolver import FILTER_COLUMNS, FilterValueResolver
from .pipeline import run_text2sql, run_text2sql_stream
from .routers.analytics import router as analytics_router
from .schema_loader import load_schema_from_file
from .snowflake_client import SnowflakeClient
from .vector_store import ingest_example_record
from .s3_logging import configure_s3_logging

configure_s3_logging(settings)

_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

# Blank-line keepalive interval for the chat stream endpoint, to stop idle connections
# being dropped during long silent steps.
STREAM_HEARTBEAT_SECS = float(os.getenv("STREAM_HEARTBEAT_SECS", "5"))


def _preview(value: str | None, limit: int = 200) -> str:
    if not value:
        return ""
    if len(value) <= limit:
        return value.replace("\n", "\\n")
    return value[: limit - 3].replace("\n", "\\n") + "..."


_filter_client: SnowflakeClient | None = None
_filter_resolver: FilterValueResolver | None = None
_chat_job_store: Any = None
_schema_tables = load_schema_from_file(settings.schema_file)
_company_filter_source = next(
    (
        (item.get("table") or item.get("name") or "").strip()
        for item in _schema_tables
        if str(item.get("table") or item.get("name") or "").strip().upper().endswith("VW_GENAI_REVENUE_SUMMARY")
    ),
    "HEXA_DEV.VW_GENAI_REVENUE_SUMMARY",
)


def _get_filter_client() -> SnowflakeClient:
    global _filter_client
    if _filter_client is None:
        _filter_client = SnowflakeClient(settings)
    return _filter_client


def _get_filter_resolver() -> FilterValueResolver:
    global _filter_resolver
    if _filter_resolver is None:
        _filter_resolver = FilterValueResolver(settings, _get_filter_client(), _schema_tables)
    return _filter_resolver


def _get_chat_job_store() -> Any:
    global _chat_job_store
    if _chat_job_store is None:
        _chat_job_store = chat_jobs.build_store(settings)
    return _chat_job_store


def _normalize_company_name(value: str | None) -> str | None:
    text = (value or "").strip()
    if not text or text.lower() == "all":
        return None
    return text


# Every endpoint is served under settings.api_prefix (API_PREFIX, default
# "/api/chatbot"), including the interactive docs. /health also stays at the
# root so container and load-balancer health checks keep working.
API_PREFIX = settings.api_prefix


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Create the analytics tables (idempotent). A failure is logged, never fatal:
    # chat must keep working even if analytics storage is unavailable.
    try:
        ensure_analytics_schema(settings.chat_history_db)
        logger.info("Analytics schema ready: db=%s", settings.chat_history_db)
    except Exception:
        logger.exception("Analytics schema migration failed; chat continues without analytics")
    # Start the journal-backed writer now so journals left by crashed or
    # recycled workers are replayed within a minute, then load live prices.
    get_default_writer()
    # Load model prices from the registry table now (seed + catalog + manual), so
    # the first chat is priced, then keep every worker in sync with it. The catalog
    # refresher reads Google's official prices in the background (never on a chat).
    try:
        employee_directory.start_default(settings)
    except Exception:
        logger.exception("Employee directory unavailable; department/country not recorded")
    price_sync.start_default_sync()
    price_catalog.start_default_refresher()
    if settings.auth_require_azure_token and not (settings.azure_ad_tenant_id and settings.azure_ad_client_id):
        logger.error("AUTH_REQUIRE_AZURE_TOKEN is set but AZURE_AD_TENANT_ID / AZURE_AD_CLIENT_ID are not; logins will fail")
    if not settings.auth_require_azure_token:
        logger.warning(
            "AUTH_REQUIRE_AZURE_TOKEN is off: /auth/login trusts the posted email. "
            "Enable it before exposing per-employee analytics."
        )
    yield
    price_catalog.stop_default_refresher()
    price_sync.stop_default_sync()
    # Delete this worker's context caches so their storage stops being billed.
    settlements = delete_context_caches()
    # Graceful shutdown (deploy or gunicorn worker recycle): write what is queued.
    close_default_writer(timeout=5.0)
    # Storage was recorded for the full TTL; shorten it to the time the caches lived.
    for call_id, hours in settlements:
        try:
            settle_cache_storage(settings.chat_history_db, call_id, hours)
        except Exception:
            logger.exception("Settling context cache storage failed: call_id=%s", call_id)


app = FastAPI(
    lifespan=_lifespan,
    title="Text2SQL Backend",
    version="1.0.0",
    docs_url=f"{API_PREFIX}/docs",
    redoc_url=f"{API_PREFIX}/redoc",
    openapi_url=f"{API_PREFIX}/openapi.json",
)
router = APIRouter()

allow_origins = settings.cors_allow_origins or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: Optional[str] = "default"
    user_email: Optional[str] = None
    company_name: Optional[str] = None


class ChatResponse(BaseModel):
    answer: Optional[str] = None
    sql: Optional[str] = None
    rows: Optional[List[Dict[str, Any]]] = None
    chart_options: Optional[Dict[str, Any]] = None
    followup_questions: Optional[List[str]] = None
    error: Optional[str] = None
    from_history: Optional[bool] = None
    is_forecast: Optional[bool] = None
    forecast_result: Optional[Dict[str, Any]] = None
    training_end_fy: Optional[int] = None
    forecast_fys: Optional[List[int]] = None
    forecast_metric: Optional[str] = None
    # Analytics id of this turn; pass it to POST /feedback to rate the answer.
    turn_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    turn_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    # 1 = helpful (thumbs up), 0 = not helpful (thumbs down).
    rating: int = Field(..., ge=0, le=1)


class FeedbackResponse(BaseModel):
    status: str = "ok"
    turn_id: str
    rating: int


class ChatJobStartResponse(BaseModel):
    job_id: str
    poll_interval_ms: int


class ChatJobPollResponse(BaseModel):
    job_id: str
    # The same event objects /chat/stream sends, in order, starting at the `since` cursor.
    events: List[Dict[str, Any]] = Field(default_factory=list)
    # Pass back as `since` on the next poll.
    next_since: int
    done: bool


class ChatJobStartResponse(BaseModel):
    job_id: str
    poll_interval_ms: int


class ChatJobPollResponse(BaseModel):
    job_id: str
    # The same event objects /chat/stream sends, in order, starting at the `since` cursor.
    events: List[Dict[str, Any]] = Field(default_factory=list)
    # Pass back as `since` on the next poll.
    next_since: int
    done: bool


class ExampleIngestRequest(BaseModel):
    question: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1, description="SQL query to store for retrieval.")


class ExampleIngestResponse(BaseModel):
    status: str = "ok"
    collection: str = "question_query_examples"
    id: str


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    # Azure AD (MSAL) ID token proving the caller owns `email`. Required when
    # AUTH_REQUIRE_AZURE_TOKEN is set; verified whenever Azure AD is configured.
    id_token: Optional[str] = Field(default=None, max_length=20000)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    email: str
    access: Dict[str, Any]


class CompanyOptionsResponse(BaseModel):
    companies: List[str] = Field(default_factory=list)


class FilterCacheRefreshResponse(BaseModel):
    status: str = "ok"
    columns: List[str] = Field(default_factory=list)
    epoch: int
    cache_key: str
    user_email: Optional[str] = None


def _verify_login_identity(request: "LoginRequest", email: str) -> None:
    """Reject the login unless the posted Azure AD token proves the caller owns `email`."""
    configured = bool(settings.azure_ad_tenant_id and settings.azure_ad_client_id)
    if not request.id_token:
        if settings.auth_require_azure_token:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Azure AD sign-in token required")
        return
    if not configured:
        if settings.auth_require_azure_token:
            raise HTTPException(status_code=500, detail="Azure AD verification is not configured")
        return
    try:
        verify_id_token(
            request.id_token,
            tenant_id=settings.azure_ad_tenant_id,
            client_id=settings.azure_ad_client_id,
            expected_email=email,
        )
    except AzureTokenError as exc:
        logger.info("Login denied: %s", exc)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Azure AD sign-in could not be verified") from exc


@app.get("/health")
@router.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@router.post("/auth/login", response_model=LoginResponse)
def login(request: LoginRequest) -> LoginResponse:
    email = request.email.strip()
    if not _EMAIL_RE.match(email):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid email format",
        )
    logger.info("Login attempt: email=%s", _preview(email, 120))
    _verify_login_identity(request, email)
    try:
        user = lookup_user(email)
    except Exception as exc:
        logger.exception("Login lookup failed: %s", exc)
        raise HTTPException(status_code=500, detail="User lookup failed") from exc
    if not user:
        logger.info("Login denied: email not found in access table")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email not authorized",
        )
    canonical_email = user.get("EMAILID") or email
    access = {
        "login_page": user.get("LOGIN_PAGE"),
        "tab_name": user.get("TAB_NAME"),
        "report_name": user.get("REPORT_NAME"),
        "blh_report": user.get("BLH_REPORT"),
        "pam": user.get("PAM"),
    }
    token = create_access_token(canonical_email, extra_claims={"access": access})
    return LoginResponse(
        access_token=token,
        expires_in=settings.jwt_expiry_minutes * 60,
        email=canonical_email,
        access=access,
    )


@router.post("/auth/refresh", response_model=LoginResponse)
def refresh_token(
    current_user: Dict[str, Any] = Depends(get_current_user_for_refresh),
) -> LoginResponse:
    email = current_user.get("email") or current_user.get("sub")
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing subject",
        )
    access = current_user.get("access") or {}
    token = create_access_token(email, extra_claims={"access": access})
    logger.info("Token refreshed: email=%s", _preview(email, 120))
    return LoginResponse(
        access_token=token,
        expires_in=settings.jwt_expiry_minutes * 60,
        email=email,
        access=access,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> ChatResponse:
    user_email = current_user.get("email") or current_user.get("sub")
    company_name = _normalize_company_name(request.company_name)
    logger.info(
        "Chat request: session=%s email=%s company=%s question=%s",
        request.session_id,
        _preview(user_email, 120),
        _preview(company_name, 120),
        _preview(request.question, 240),
    )
    try:
        result = run_text2sql(
            request.question,
            session_id=request.session_id or "default",
            user_email=user_email,
            company_name=company_name,
        )
    except Exception as exc:
        logger.exception("Chat request failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    logger.info(
        "Chat response: sql=%s rows=%s followups=%s",
        _preview(result.get("sql"), 160),
        len(result.get("rows") or []),
        len(result.get("followup_questions") or []),
    )
    from_history = bool(result.get("from_history"))
    sql = result.get("sql") if not from_history else None
    rows = result.get("rows") if not from_history else None
    chart_options = result.get("chart_options") if not from_history else None
    return ChatResponse(
        answer=result.get("answer"),
        sql=sql,
        rows=rows,
        chart_options=chart_options,
        followup_questions=result.get("followup_questions"),
        error=result.get("error"),
        from_history=from_history,
        is_forecast=bool(result.get("is_forecast")),
        forecast_result=result.get("forecast_result"),
        training_end_fy=(result.get("forecast_result") or {}).get("training_end_fy"),
        forecast_fys=(result.get("forecast_result") or {}).get("forecast_fys"),
        forecast_metric=result.get("forecast_metric"),
        turn_id=result.get("turn_id"),
    )


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    request: FeedbackRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> FeedbackResponse:
    """Rate one of the caller's own answers (1 = helpful, 0 = not helpful)."""
    email = current_user.get("email") or current_user.get("sub") or ""
    writer = get_default_writer()
    if writer is not None:
        # The turn row is written asynchronously; give a just-finished turn time to land.
        writer.flush(timeout=3.0)
    try:
        outcome = set_turn_rating(settings.chat_history_db, request.turn_id, email, request.rating)
    except Exception as exc:
        logger.exception("Feedback write failed: turn_id=%s", request.turn_id)
        raise HTTPException(status_code=503, detail="Feedback could not be saved; please retry") from exc
    if outcome == "not_found":
        raise HTTPException(status_code=404, detail="Answer not found")
    if outcome == "forbidden":
        raise HTTPException(status_code=403, detail="You can only rate your own answers")
    logger.info("Feedback saved: turn_id=%s rating=%s", request.turn_id, request.rating)
    return FeedbackResponse(turn_id=request.turn_id, rating=request.rating)


@router.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> StreamingResponse:
    user_email = current_user.get("email") or current_user.get("sub")
    company_name = _normalize_company_name(request.company_name)
    logger.info(
        "Chat stream: session=%s email=%s company=%s question=%s",
        request.session_id,
        _preview(user_email, 120),
        _preview(company_name, 120),
        _preview(request.question, 240),
    )

    def event_stream():
        # The pipeline goes silent for long stretches - SQL generation alone runs
        # ~17s - and an idle connection gets dropped by intermediaries between the
        # browser and here, which kills the request mid-flight. So run the graph on
        # a worker thread and emit a blank line whenever nothing has been produced
        # for a few seconds. The client skips empty lines, so this needs no
        # cooperation from the frontend.
        events: "queue.Queue[Any]" = queue.Queue()
        done = object()

        def produce() -> None:
            try:
                for event in run_text2sql_stream(
                    request.question,
                    session_id=request.session_id or "default",
                    user_email=user_email,
                    company_name=company_name,
                ):
                    events.put(event)
            except Exception as exc:
                logger.exception("Chat stream failed: %s", exc)
                events.put({"stage": "error", "error": str(exc)})
            finally:
                events.put(done)

        worker = threading.Thread(target=produce, name="chat-stream", daemon=True)
        worker.start()

        while True:
            try:
                item = events.get(timeout=STREAM_HEARTBEAT_SECS)
            except queue.Empty:
                yield "\n"
                continue
            if item is done:
                break
            yield json.dumps(item, ensure_ascii=True) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# Polling alternative to /chat/stream for networks whose proxies hold a streamed body
# until it ends (see app/chat_jobs.py).
@router.post("/chat/jobs", status_code=status.HTTP_202_ACCEPTED, response_model=ChatJobStartResponse)
def chat_job_start(
    request: ChatRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> ChatJobStartResponse:
    user_email = current_user.get("email") or current_user.get("sub")
    company_name = _normalize_company_name(request.company_name)
    job_id = chat_jobs.start_job(
        _get_chat_job_store(),
        str(user_email or ""),
        lambda: run_text2sql_stream(
            request.question,
            session_id=request.session_id or "default",
            user_email=user_email,
            company_name=company_name,
        ),
    )
    logger.info(
        "Chat job %s: session=%s email=%s company=%s question=%s",
        job_id,
        request.session_id,
        _preview(user_email, 120),
        _preview(company_name, 120),
        _preview(request.question, 240),
    )
    return ChatJobStartResponse(job_id=job_id, poll_interval_ms=settings.chat_job_poll_interval_ms)


@router.get("/chat/jobs/{job_id}", response_model=ChatJobPollResponse)
def chat_job_poll(
    job_id: str,
    response: Response,
    since: int = Query(0, ge=0),
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> ChatJobPollResponse:
    response.headers["Cache-Control"] = "no-store"
    user_email = current_user.get("email") or current_user.get("sub")
    snapshot = _get_chat_job_store().read(job_id, since)
    # Another user's job is reported exactly like a missing one.
    if snapshot is None or snapshot.owner != str(user_email or ""):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    events = list(snapshot.events)
    done = snapshot.finished
    if not done and time.time() - snapshot.updated_at > settings.chat_job_stale_seconds:
        logger.warning("Chat job %s stopped reporting; marking it failed", job_id)
        events.append({"stage": "error", "error": "The request stopped unexpectedly. Please try again."})
        done = True
    return ChatJobPollResponse(
        job_id=job_id,
        events=events,
        next_since=since + len(snapshot.events),
        done=done,
    )


@router.post("/vector/examples/ingest", response_model=ExampleIngestResponse)
def ingest_example(
    request: ExampleIngestRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> ExampleIngestResponse:
    logger.info(
        "Example ingest request: question=%s",
        _preview(request.question, 220),
    )
    try:
        doc_id = ingest_example_record(
            settings=settings,
            question=request.question,
            sql=request.query,
        )
    except Exception as exc:
        logger.exception("Example ingest failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ExampleIngestResponse(id=doc_id, collection=settings.qdrant_collection)


@router.get("/filters/companies", response_model=CompanyOptionsResponse)
def list_companies(
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> CompanyOptionsResponse:
    user_email = str(current_user.get("email") or current_user.get("sub") or "").strip()
    if not user_email:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token missing subject")
    logger.info("Company filter request: email=%s", _preview(user_email, 120))
    try:
        companies = _get_filter_client().fetch_distinct_companies(
            table_name=_company_filter_source,
            user_email=user_email,
            max_rows=max(200, settings.max_rows * 5),
        )
    except Exception as exc:
        logger.exception("Company filter lookup failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return CompanyOptionsResponse(companies=companies)


@router.post("/filters/cache/refresh", response_model=FilterCacheRefreshResponse)
def refresh_filter_cache(
    current_user: Dict[str, Any] = Depends(get_current_user),
    user_email: Optional[str] = Query(None, min_length=1),
) -> FilterCacheRefreshResponse:
    token_email = str(current_user.get("email") or current_user.get("sub") or "").strip()
    refresh_email = (user_email or token_email or settings.filter_cache_refresh_user_email or "").strip()
    if not refresh_email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="user_email is required for filter cache refresh. Provide ?user_email=... or set FILTER_CACHE_REFRESH_USER_EMAIL.",
        )
    if token_email and refresh_email.lower() != token_email.lower():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="user_email must match authenticated user",
        )
    logger.info("Filter value cache refresh requested: email=%s", _preview(refresh_email, 120))
    try:
        payload = _get_filter_resolver().refresh(user_email=refresh_email)
    except Exception as exc:
        logger.exception("Filter value cache refresh failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return FilterCacheRefreshResponse(
        columns=list(FILTER_COLUMNS),
        epoch=int(payload.get("epoch") or 0),
        cache_key=settings.filter_cache_redis_key,
        user_email=refresh_email,
    )


app.include_router(router, prefix=API_PREFIX)
app.include_router(analytics_router, prefix=API_PREFIX)
