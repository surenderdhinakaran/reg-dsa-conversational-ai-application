"""Response models for the usage-analytics API.

Units: costs in USD, latency in seconds, rates and shares in percent (0-100).
Dates are local dates in the configured analytics UTC offset.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class DateBounds(BaseModel):
    min_date: date | None = None
    max_date: date | None = None


class FiltersResponse(BaseModel):
    departments: list[str]
    countries: list[str]
    models: list[str] = Field(description="'All' first, then the billed (answering) models seen in the data.")
    providers: list[str] = Field(default_factory=lambda: ["All"], description="'All' first, then providers seen.")
    date_bounds: DateBounds
    utc_offset_minutes: int


class AppliedFilters(BaseModel):
    start_date: date
    end_date: date
    lp_start_date: date
    lp_end_date: date
    department: str | None = None
    work_country: str | None = None
    model: str | None = None
    provider: str | None = None


class SparkPoint(BaseModel):
    date: date
    value: float | None = None


class KpiCard(BaseModel):
    key: str
    label: str
    value: float | None = None
    lp_value: float | None = None
    variance_pct: float | None = Field(
        default=None, description="Relative change vs last period, in %. None when LP is 0 or missing."
    )
    variance_pts: float | None = Field(
        default=None, description="Rate cards only: change vs last period in percentage points."
    )
    unit: Literal["count", "usd", "percent", "seconds", "ratio", "tokens"]
    sparkline: list[SparkPoint] | None = None
    details: dict[str, float | None] | None = Field(
        default=None, description="Extra figures shown on the card, e.g. cache hit rate on Tokens In."
    )


class KpisResponse(BaseModel):
    filters: AppliedFilters
    primary: list[KpiCard]
    secondary: list[KpiCard]


class DailyTrendPoint(BaseModel):
    date: date
    total_questions: int
    unique_users: int
    success_rate: float | None = None


class TimeOfDaySlot(BaseModel):
    slot: Literal["AM", "Midday", "PM", "Night"]
    hours: str
    questions: int
    unique_users: int
    share_pct: float


class TrendsResponse(BaseModel):
    filters: AppliedFilters
    daily: list[DailyTrendPoint]
    time_of_day: list[TimeOfDaySlot]


class ShareRow(BaseModel):
    name: str
    questions: int
    share_pct: float


class DayOfWeekRow(BaseModel):
    day: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    days_in_period: int
    avg_questions: float
    avg_cost_usd: float


class CountryRow(BaseModel):
    country: str
    total_questions: int
    unique_users: int


class BreakdownsResponse(BaseModel):
    filters: AppliedFilters
    by_department: list[ShareRow]
    by_subject_area: list[ShareRow]
    by_day_of_week: list[DayOfWeekRow]
    by_country: list[CountryRow]


class TopUserRow(BaseModel):
    user_id: str
    name: str | None = None
    department: str | None = None
    country: str | None = None
    questions: int
    sessions: int
    llm_cost_usd: float
    share_of_cost_pct: float | None = None
    helpful_pct: float | None = Field(default=None, description="None when the user rated nothing.")
    last_active: str | None = Field(default=None, description="Local timestamp of the latest question.")
    status: Literal["Active", "Inactive"]


class TopUsersResponse(BaseModel):
    filters: AppliedFilters
    page: int
    page_size: int
    total_users: int
    total_pages: int
    sort_by: str
    rows: list[TopUserRow]


# --------------------------------------------------------------------------- Cost & Tokens tab

ModelFamily = Literal["pro", "flash", "other"]


class MonthProjection(BaseModel):
    month: str = Field(description="YYYY-MM of end_date.")
    mtd_start: date
    mtd_end: date
    days_elapsed: int
    days_in_month: int
    mtd_cost_usd: float
    projected_cost_usd: float = Field(description="MTD cost / days elapsed x days in month.")
    is_complete: bool


class CostKpisResponse(BaseModel):
    filters: AppliedFilters
    primary: list[KpiCard]
    secondary: list[KpiCard]
    month_projection: MonthProjection


class ModelInfo(BaseModel):
    model: str = Field(description="Billed model: the model that answered. Cost is computed on it.")
    family: ModelFamily
    priced: bool = Field(description="False while any call of this model is waiting for a price.")
    provider: str | None = None


class DailyCostPoint(BaseModel):
    date: date
    total_cost_usd: float
    by_model: dict[str, float]


class CostTrendSummary(BaseModel):
    weekday_avg_cost_usd: float
    weekend_avg_cost_usd: float
    weekday_days: int
    weekend_days: int
    peak_date: date | None = None
    peak_cost_usd: float | None = None


class CostTrendsResponse(BaseModel):
    filters: AppliedFilters
    models: list[ModelInfo]
    daily: list[DailyCostPoint]
    summary: CostTrendSummary


class PriceRates(BaseModel):
    """USD per 1M tokens."""

    price_id: int | None = None
    source: str | None = Field(default=None, description="manual | catalog | seed | provisioned_throughput")
    effective_from: str | None = None
    currency: str = "USD"
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    cache_write_per_million: float | None = None
    long_context_threshold: int | None = None
    long_input_per_million: float | None = None
    long_cached_input_per_million: float | None = None
    long_output_per_million: float | None = None
    effective_to: str | None = None
    storage_per_million_hour: float | None = None
    billing_unit: str = "token"


class ModelMixRow(BaseModel):
    model: str = Field(description="Billed model: the model that answered.")
    family: ModelFamily
    priced: bool
    provider: str | None = None
    requested_models: list[str] = Field(
        default_factory=list, description="Models the app asked for that this model served."
    )
    unpriced_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    current_price: PriceRates | None = Field(default=None, description="Price in effect now; None = no price.")
    calls: int
    failed_calls: int
    total_tokens: int
    cost_usd: float
    calls_share_pct: float
    cost_share_pct: float
    avg_cost_per_call_usd: float | None = None


class ModelMixResponse(BaseModel):
    filters: AppliedFilters
    total_calls: int
    total_cost_usd: float
    rows: list[ModelMixRow]
    insight: str


class PipelineStepRow(BaseModel):
    step_name: str
    label: str
    model: str
    provider: str | None = None
    requested_models: list[str] = Field(default_factory=list)
    calls: int
    failed_calls: int
    avg_input_tokens: float | None = Field(default=None, description="Per successful call.")
    avg_output_tokens: float | None = Field(default=None, description="Per successful call; thinking + answer.")
    cost_usd: float
    cost_share_pct: float


class PipelineStepsResponse(BaseModel):
    filters: AppliedFilters
    total_cost_usd: float
    rows: list[PipelineStepRow]


class TokenPart(BaseModel):
    part: Literal["input_uncached", "input_cached", "output_thinking", "output_answer"]
    label: str
    tokens: int
    share_pct: float


class DepartmentCostRow(BaseModel):
    department: str
    questions: int
    total_cost_usd: float
    avg_cost_per_question_usd: float | None = None


class TokenCompositionResponse(BaseModel):
    filters: AppliedFilters
    total_tokens: int
    parts: list[TokenPart]
    by_department: list[DepartmentCostRow]


class ExpensiveQuestionRow(BaseModel):
    turn_id: str
    timestamp: str = Field(description="Local time of the question.")
    user_name: str | None = None
    question: str
    badges: list[str]
    status: str
    steps: int
    tokens: int
    cost_usd: float


class ExpensiveQuestionsResponse(BaseModel):
    filters: AppliedFilters
    limit: int
    rows: list[ExpensiveQuestionRow]


# --------------------------------------------------------------------------- Conversation Log tab

QuickFilter = Literal["all", "failed", "not_helpful", "slow"]


class ConversationItem(BaseModel):
    turn_id: str
    timestamp: str = Field(description="Local time of the question.")
    session_id: str | None = None
    user_id: str | None = None
    user_name: str | None = None
    department: str | None = None
    country: str | None = None
    question: str
    subject_area: str | None = None
    status: str
    badges: list[str]
    steps: int
    tokens: int
    cost_usd: float
    latency_seconds: float
    user_rating: int | None = None


class ConversationsResponse(BaseModel):
    filters: AppliedFilters
    search: str | None = None
    quick_filter: QuickFilter
    page: int
    page_size: int
    total_records: int
    total_pages: int
    items: list[ConversationItem]


class ConversationUser(BaseModel):
    user_id: str | None = None
    name: str | None = None
    email: str | None = None
    department: str | None = None
    country: str | None = None


class TokenBreakdown(BaseModel):
    total: int
    input_uncached: int
    input_cached: int
    output_thinking: int
    output_answer: int


class LlmCallTrace(BaseModel):
    """One LLM request inside a pipeline step."""

    call_id: str
    provider: str | None = None
    requested_model: str | None = None
    response_model: str | None = None
    billed_model: str
    rerouted: bool = False
    service_tier: str | None = None
    status: str
    error_message: str | None = None
    latency_seconds: float | None = None
    input_tokens_uncached: int
    input_tokens_cached: int
    input_tokens_cache_write: int = 0
    output_tokens_thinking: int
    output_tokens_answer: int
    cost_usd: float
    input_cost_usd: float = 0.0
    cached_input_cost_usd: float = 0.0
    cache_write_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    priced: bool
    price_source: str | None = None
    price_id: int | None = None
    input_per_million: float | None = None
    cached_input_per_million: float | None = None
    output_per_million: float | None = None


class PipelineTraceStep(BaseModel):
    step_order: int
    step_name: str
    label: str
    model_name: str | None = None
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    thinking_tokens: int
    latency_seconds: float
    cost_usd: float
    status: str
    error_message: str | None = None
    llm_calls: int
    calls: list[LlmCallTrace] = Field(default_factory=list)


class ConversationDetail(BaseModel):
    turn_id: str
    session_id: str | None = None
    timestamp: str
    question: str
    user: ConversationUser
    subject_area: str | None = None
    status: str
    badges: list[str]
    is_follow_up: bool
    has_sql_repaired: bool
    total_cost_usd: float
    tokens: TokenBreakdown
    latency_seconds: float
    user_rating: int | None = None
    generated_sql: str | None = None
    answer_text: str | None = None
    steps: list[PipelineTraceStep]


# --------------------------------------------------------------------------- pricing / telemetry health


class ModelPriceInfo(BaseModel):
    model: str
    provider: str | None = None
    source: str | None = None
    effective_from: str | None = None
    price_id: int | None = None
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    long_context_threshold: int | None = None
    long_input_per_million: float | None = None
    long_output_per_million: float | None = None


class ModelRoutingRow(BaseModel):
    provider: str | None = None
    requested_model: str = Field(description="Model the application asked for.")
    response_model: str = Field(description="Model the provider reported as answering (billed model).")
    rerouted: bool = Field(description="True when the provider served a different model than requested.")
    calls: int
    failed_calls: int
    unpriced_calls: int
    tokens_in: int
    tokens_out: int
    cost_usd: float
    cost_share_pct: float
    first_seen: str | None = None
    last_seen: str | None = None
    current_price: PriceRates | None = None


class ModelRoutingResponse(BaseModel):
    filters: AppliedFilters
    total_calls: int
    rerouted_calls: int
    rerouted_cost_usd: float
    unpriced_calls: int
    rows: list[ModelRoutingRow]
    insight: str


class UnpricedModel(BaseModel):
    model: str
    provider: str | None = None
    calls: int
    tokens_in: int
    tokens_out: int
    first_seen: str | None = None
    last_seen: str | None = None


class PricedModelRow(BaseModel):
    model: str
    provider: str | None = None
    aliases: list[str] = Field(default_factory=list)
    current_price: PriceRates | None = None
    versions: int = Field(description="Stored price versions (manual/catalog/seed) for this model and provider.")
    calls: int = Field(default=0, description="Calls billed to this model (all time).")
    cost_usd: float = 0.0
    last_used: str | None = None


class PricingModelsResponse(BaseModel):
    models: list[PricedModelRow]
    unpriced: list[UnpricedModel] = Field(description="Models answering calls with no price yet: add a price to fix.")


class PriceVersion(PriceRates):
    model: str
    provider: str | None = None
    note: str | None = None
    created_by: str | None = None
    created_at: str


class PriceHistoryResponse(BaseModel):
    model: str
    current_price: PriceRates | None = None
    versions: list[PriceVersion]


class PriceCreate(BaseModel):
    """A new price version. Rates are USD per 1M tokens."""

    model: str = Field(
        min_length=1, max_length=200, description="Model id as the provider reports it, e.g. 'gemini-2.5-flash'."
    )
    provider: str | None = Field(
        default=None,
        max_length=50,
        description=(
            "google (Gemini Developer API) | google_vertex (Vertex AI) | openai | anthropic | aws_bedrock | ...; "
            "inferred when empty."
        ),
    )
    input_per_million: float = Field(ge=0)
    cached_input_per_million: float | None = Field(default=None, ge=0, description="Defaults to the input rate.")
    output_per_million: float = Field(ge=0, description="Thinking/reasoning tokens are billed at this rate too.")
    cache_write_per_million: float | None = Field(default=None, ge=0)
    long_context_threshold: int | None = Field(default=None, gt=0)
    long_input_per_million: float | None = Field(default=None, ge=0)
    long_cached_input_per_million: float | None = Field(default=None, ge=0)
    long_output_per_million: float | None = Field(default=None, ge=0)
    effective_from: str | None = Field(default=None, description="ISO date/time (UTC if no offset). Default: now.")
    effective_to: str | None = Field(
        default=None,
        description="ISO date/time the price stops applying (exclusive). Empty: until replaced by a newer price.",
    )
    storage_per_million_hour: float | None = Field(
        default=None, ge=0, description="Context-cache storage, USD per 1M token-hours."
    )
    billing_unit: Literal["token", "character"] = Field(
        default="token", description="'character' for models billed per character (Google text embeddings)."
    )
    note: str | None = Field(default=None, max_length=500)


class PriceCreatedResponse(BaseModel):
    price: PriceVersion
    repriced_calls: int


class AliasSet(BaseModel):
    model: str = Field(min_length=1, max_length=200, description="Priced model this alias bills as.")
    note: str | None = Field(default=None, max_length=500)


class AliasResponse(BaseModel):
    alias: str
    model: str
    note: str | None = None
    created_by: str | None = None
    created_at: str
    repriced_calls: int = 0


class RepriceRequest(BaseModel):
    model: str | None = Field(default=None, description="Billed model to reprice; all models when empty.")
    start_date: date | None = None
    end_date: date | None = None
    force: bool = Field(
        default=False,
        description=(
            "Also recompute calls that are already priced (to correct a wrong price). Needs a model or date range."
        ),
    )


class RepriceResponse(BaseModel):
    calls: int
    steps: int
    turns: int


class PricingStatusResponse(BaseModel):
    loaded: bool = Field(description="True once live prices are in memory on the worker that answered.")
    source: str | None = None
    fetched_at: str | None = None
    last_attempt_at: str | None = None
    next_refresh_at: str | None = None
    last_error: str | None = None
    catalog_fetched_at: str | None = None
    aliases: dict[str, str] = Field(default_factory=dict)
    catalog: dict | None = Field(
        default=None, description="Automatic price updates from Google's Cloud Billing Catalog."
    )
    models: list[ModelPriceInfo]
    unpriced_calls: int = 0
    unpriced_models: list[UnpricedModel] = Field(default_factory=list)
    unpriced_steps: int = Field(description="Steps recorded before a price was known; repriced after the next fetch.")
    telemetry: dict | None = Field(default=None, description="This worker's journal/writer counters.")
    failed_calls_24h: int = Field(
        default=0, description="Provider calls that failed or timed out in the last 24h (recorded with no tokens)."
    )
    non_standard_tier_calls: int = Field(
        default=0,
        description="Calls served on flex/priority/batch tiers in the window; priced at standard list rates.",
    )
    cost_by_kind: dict[str, dict] = Field(
        default_factory=dict,
        description="Calls and cost per kind (llm, profile_refresh, embedding, cache_create, cache_storage).",
    )
    cache_cost_by_day: list[dict] = Field(
        default_factory=list, description="Context-cache creation + storage cost per UTC day (latest 14)."
    )
    outside_totals: dict | None = Field(
        default=None, description=(
            "Billed calls that belong to no question, not in totals: admin example ingest, and "
            "'unattributed_call' (an LLM call outside a tracked question; its call site needs fixing)."
        ),
    )
    held_catalog_prices: list[dict] = Field(
        default_factory=list,
        description="Catalog prices not applied (moved more than PRICING_CATALOG_HOLD_CHANGE or failed checks).",
    )
    manual_prices_behind_catalog: list[dict] = Field(
        default_factory=list,
        description="Open-ended manual prices overriding a newer, different catalog price.",
    )
