from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class IntentResult(BaseModel):
    intent: Literal[
        "data_query",
        "forecast",
        "recommendation",
        "follow_up",
        "non_data",
        "needs_clarification",
        "restricted",
    ]
    followup_action: Optional[Literal["history", "retrieval"]] = None
    standalone_question: Optional[str] = None
    # 1-indexed position, within the numbered [Turn N] history block, of the
    # prior turn standalone_question was primarily resolved against. Should
    # equal the highest turn number (the most recent turn) unless the
    # question names something present only in an earlier turn. Null when
    # the question is self-contained / not a follow-up. This makes the
    # model's turn-anchor choice legible so classify_intent() can apply a
    # deterministic recency guardrail instead of trusting it blindly -- see
    # graph.py:_is_bare_referential_followup / _anchor_is_lexically_justified.
    context_turn: Optional[int] = None
    clarification_question: Optional[str] = None
    restricted_category: Optional[Literal["sensitive", "schema_backend"]] = None
    forecast_metric: Optional[str] = None
    forecast_horizon_years: Optional[int] = None
    hierarchy_filters: dict[str, str] = Field(default_factory=dict)
    reason: Optional[str] = None


class SQLGenerationResult(BaseModel):
    sql: str = Field(..., description="Read-only SQL query")
    assumptions: Optional[list[str] | str] = None
    # Optional escape hatch: set instead of sql when no schema table/column
    # corresponds to the concept the question asks about. Lets the model say
    # so plainly without inventing a fake SQL query to carry the message.
    no_data_reason: Optional[str] = None


ChartType = Literal[
    "bar",
    "hbar",
    "line",
    "area",
    "pie",
    "donut",
    "grouped_bar",
    "stacked_bar",
    "multi_line",
    "scatter",
    "waterfall",
    "funnel",
    "treemap",
    "heatmap",
    "table",
]


class ChartOption(BaseModel):
    """A single selectable chart for a result table.

    x/y/series are per-option overrides: when the LLM picks several charts for the
    same data they often need different axes (a trend over time vs. a breakdown by
    category). When unset the frontend falls back to the top-level ChartOptions
    values, which is what the deterministic presets rely on.
    """

    chart_type: ChartType
    label: str
    x: Optional[str] = None
    y: Optional[str] = None
    series: Optional[str] = None
    title: Optional[str] = None
    reason: Optional[str] = None


class ChartPick(BaseModel):
    """One chart proposed by the LLM chart selector."""

    chart_type: str
    x: Optional[str] = None
    y: Optional[str] = None
    series: Optional[str] = None
    title: Optional[str] = None
    label: Optional[str] = None
    reason: Optional[str] = None


class ChartSelection(BaseModel):
    charts: list[ChartPick] = Field(default_factory=list)


class ChartOptions(BaseModel):
    """Deterministic preset of chart types offered for a result table.

    The backend classifies the result "shape" (how many dimension vs. measure
    columns) and returns the ordered set of chart types the frontend can toggle
    between. The first entry of `options` matches `default`.
    """

    shape: str = "none"
    dimensions: list[str] = Field(default_factory=list)
    measures: list[str] = Field(default_factory=list)
    x: Optional[str] = None
    y: Optional[str] = None
    series: Optional[str] = None
    title: Optional[str] = None
    options: list[ChartOption] = Field(default_factory=list)
    default: Optional[str] = None


class FollowUpSuggestions(BaseModel):
    questions: list[str] = Field(default_factory=list)


class ForecastModelType(str, Enum):
    EXPONENTIAL_SMOOTHING = "exponential_smoothing"
    ARIMA = "arima"
    SARIMAX = "sarimax"
    XGBOOST = "xgboost"
    AUTO_ARIMA = "auto_arima"
    AUTO_ETS = "auto_ets"
    AUTO_THETA = "auto_theta"
    LINEAR_TREND = "linear_trend"


class ForecastPoint(BaseModel):
    period: str
    value: float
    lower_bound: float
    upper_bound: float


class ForecastResult(BaseModel):
    forecast_points: list[ForecastPoint] = Field(default_factory=list)
    monthly_forecast_points: list[ForecastPoint] = Field(default_factory=list)
    comparison_forecast_points: dict[str, list[ForecastPoint]] = Field(default_factory=dict)
    comparison_monthly_points: dict[str, list[ForecastPoint]] = Field(default_factory=dict)
    comparison_backtest: dict[str, list[dict[str, float | str]]] = Field(default_factory=dict)
    comparison_metrics: dict[str, dict[str, float | int | str]] = Field(default_factory=dict)
    comparison_metrics_list: list[dict[str, float | int | str]] = Field(default_factory=list)
    model_type: ForecastModelType = ForecastModelType.LINEAR_TREND
    training_end_fy: int
    forecast_fys: list[int] = Field(default_factory=list)
    confidence_level: int = 80
    model_metadata: dict[str, str] = Field(default_factory=dict)
    training_data_points: int = 0
    rmse_backtest: float = 0.0
    mae_backtest: float = 0.0
    notes: str = ""
