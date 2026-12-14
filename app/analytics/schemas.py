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
    models: list[str] = Field(description="'All' first, then individual model names.")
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
    model: str
    family: ModelFamily
    priced: bool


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


class ModelMixRow(BaseModel):
    model: str
    family: ModelFamily
    priced: bool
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
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    long_context_threshold: int | None = None
    long_input_per_million: float | None = None
    long_output_per_million: float | None = None


class PricingStatusResponse(BaseModel):
    loaded: bool = Field(description="True once live prices are in memory on the worker that answered.")
    source: str | None = None
    fetched_at: str | None = None
    last_attempt_at: str | None = None
    next_refresh_at: str | None = None
    last_error: str | None = None
    models: list[ModelPriceInfo]
    unpriced_steps: int = Field(description="Steps recorded before a price was known; repriced after the next fetch.")
    telemetry: dict | None = Field(default=None, description="This worker's journal/writer counters.")
