"""Aggregation queries behind the Cost & Tokens tab.

Cost and token figures come from individual LLM calls
(``chatbot_llm_call_analytics``, one row per request), exposed as a ``calls``
CTE built on the same filtered turn set as the Overview tab. That keeps one
source of truth and lets the model filter apply per call: with ``model`` set,
only calls billed to that model count.

Model naming:
- requested model = what the application asked for (config).
- response / billed model = what the provider says answered. Cost is always
  computed on this one, so a retired model routed to a successor is charged
  at the successor's price.

Definitions:
- Tokens In = uncached + cached input. Cache hit rate = cached / Tokens In.
- Tokens Out = thinking + visible answer. Thinking share = thinking / Tokens Out.
- A failed call is one that raised after retries; it has no tokens or cost.
- Avg input/output tokens per pipeline step are per successful call.
- Weekend = Saturday and Sunday.
- Month projection = month-to-date cost / days elapsed x days in month, for the
  month containing end_date (start_date is ignored for MTD).
"""

from __future__ import annotations

import calendar
import json
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from . import schemas
from .pricing import effective_price, price_to_dict
from .queries import (
    _SESSION_KEY,
    UNKNOWN_LABEL,
    AnalyticsFilters,
    AnalyticsRepository,
    _base_cte,
    _round,
    percent,
    ratio,
    variance_pct,
    variance_pts,
)

SQL_REPAIRED_BADGE = "SQL repaired"
WEEKEND_DAYS = (5, 6)  # Saturday, Sunday

STEP_LABELS: dict[str, str] = {
    "classify_intent": "Intent detection",
    "resolve_hierarchy_filters": "Filter resolution",
    "retrieve_context": "Context retrieval",
    "generate_sql": "SQL generation",
    "repair_sql": "SQL repair",
    "validate_sql": "SQL validation",
    "recommendation_fallback_sql": "Recommendation fallback SQL",
    "execute_sql": "Warehouse query",
    "format_results": "Result formatting",
    "generate_answer": "Answer generation",
    "forecast": "Forecast",
    "generate_forecast_answer": "Forecast answer",
    "suggest_followups": "Follow-up suggestions",
    "chart": "Chart selection",
    "non_data": "General reply",
    "restricted": "Restricted reply",
    "clarify": "Clarification",
    "error": "Error reply",
    "store_history": "History storage",
    "follow_up_answer": "Follow-up answer",
    "refine": "Refine request",
}

_CALLS_CTE = """
    , calls AS (
        SELECT
            f.turn_id,
            f.local_ts,
            f.department,
            COALESCE(c.step_name, '') AS step_name,
            c.billed_model AS model,
            COALESCE(c.requested_model, c.billed_model) AS requested_model,
            COALESCE(c.provider, 'unknown') AS provider,
            c.rerouted,
            c.created_at,
            c.input_tokens_uncached + c.input_tokens_cache_write AS in_uncached,
            c.input_tokens_cached AS in_cached,
            c.output_tokens_thinking AS out_thinking,
            c.output_tokens_answer AS out_answer,
            c.cost_usd AS cost,
            c.priced,
            c.status
        FROM f
        JOIN chatbot_llm_call_analytics c ON c.turn_id = f.turn_id
        WHERE (:model IS NULL OR c.billed_model = :model)
          AND (:provider IS NULL OR c.provider = :provider)
    )
"""

_TOKENS = "in_uncached + in_cached + out_thinking + out_answer"
_FAILED = "CASE WHEN status != 'success' THEN 1 ELSE 0 END"
_SUCCEEDED = "CASE WHEN status = 'success' THEN 1 ELSE 0 END"
_UNPRICED = "CASE WHEN status = 'success' AND priced = 0 THEN 1 ELSE 0 END"


def model_family(model: str | None) -> str:
    name = (model or "").lower()
    if "flash" in name:
        return "flash"
    if "pro" in name:
        return "pro"
    return "other"


def is_priced(model: str | None) -> bool:
    return effective_price(model)[1] is not None


def current_price(model: str | None, provider: str | None = None) -> schemas.PriceRates | None:
    """The base price in effect now for ``model`` on ``provider`` (manual > catalog > seed), or None."""
    key, price = effective_price(model, provider=provider)
    if price is None:
        return None
    data = price_to_dict(key or "", price)
    data.pop("model", None)
    data.pop("provider", None)
    return schemas.PriceRates(**data)


@dataclass(frozen=True)
class CostTotals:
    questions: int
    users: int
    conversations: int
    calls: int
    failed: int
    cost: float
    in_uncached: int
    in_cached: int
    out_thinking: int
    out_answer: int

    @property
    def tokens_in(self) -> int:
        return self.in_uncached + self.in_cached

    @property
    def tokens_out(self) -> int:
        return self.out_thinking + self.out_answer

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    @property
    def cache_hit_rate(self) -> float | None:
        return percent(self.in_cached, self.tokens_in)

    @property
    def thinking_share(self) -> float | None:
        return percent(self.out_thinking, self.tokens_out)

    @property
    def failed_pct(self) -> float | None:
        return percent(self.failed, self.calls)


class CostRepository(AnalyticsRepository):
    def _calls_query(self, f: AnalyticsFilters, select_sql: str, extra: dict[str, Any] | None = None):
        cte, params = _base_cte(f)
        if extra:
            params.update(extra)
        return self._conn.execute(cte + _CALLS_CTE + select_sql, params).fetchall()

    # -- building blocks ---------------------------------------------------

    def cost_totals(self, f: AnalyticsFilters) -> CostTotals:
        turns = self._query(
            f,
            f"SELECT COUNT(*) AS questions, COUNT(DISTINCT user_id) AS users, "
            f"COUNT(DISTINCT {_SESSION_KEY}) AS conversations FROM f",
        )[0]
        calls = self._calls_query(
            f,
            f"""
            SELECT
                COUNT(*) AS calls,
                COALESCE(SUM({_FAILED}), 0) AS failed,
                COALESCE(SUM(cost), 0) AS cost,
                COALESCE(SUM(in_uncached), 0) AS in_uncached,
                COALESCE(SUM(in_cached), 0) AS in_cached,
                COALESCE(SUM(out_thinking), 0) AS out_thinking,
                COALESCE(SUM(out_answer), 0) AS out_answer
            FROM calls
            """,
        )[0]
        return CostTotals(
            questions=turns["questions"], users=turns["users"], conversations=turns["conversations"], **dict(calls)
        )

    def month_projection(self, f: AnalyticsFilters) -> schemas.MonthProjection:
        end = f.end_date
        days_in_month = calendar.monthrange(end.year, end.month)[1]
        mtd = replace(f, start_date=end.replace(day=1), end_date=end)
        mtd_cost = self.cost_totals(mtd).cost
        return schemas.MonthProjection(
            month=f"{end.year:04d}-{end.month:02d}",
            mtd_start=mtd.start_date,
            mtd_end=end,
            days_elapsed=end.day,
            days_in_month=days_in_month,
            mtd_cost_usd=_round(mtd_cost) or 0.0,
            projected_cost_usd=_round(mtd_cost / end.day * days_in_month) or 0.0,
            is_complete=end.day == days_in_month,
        )

    # -- endpoints ---------------------------------------------------------

    def cost_kpis(self, f: AnalyticsFilters) -> schemas.CostKpisResponse:
        cur = self.cost_totals(f)
        lp = self.cost_totals(f.previous())

        def card(key, label, unit, value, lp_value, *, rate=False, details=None) -> schemas.KpiCard:
            return schemas.KpiCard(
                key=key,
                label=label,
                unit=unit,
                value=_round(value),
                lp_value=_round(lp_value),
                variance_pct=None if rate else _round(variance_pct(value, lp_value), 2),
                variance_pts=_round(variance_pts(value, lp_value), 2) if rate else None,
                details={k: _round(v, 4) for k, v in details.items()} if details else None,
            )

        primary = [
            card("total_llm_cost", "Total LLM Cost", "usd", cur.cost, lp.cost),
            card("avg_cost_per_question", "Avg Cost / Question", "usd",
                 ratio(cur.cost, cur.questions), ratio(lp.cost, lp.questions)),
            card("tokens_in", "Tokens In", "tokens", cur.tokens_in, lp.tokens_in,
                 details={"cached_tokens": cur.in_cached, "uncached_tokens": cur.in_uncached,
                          "cache_hit_rate_pct": cur.cache_hit_rate}),
            card("tokens_out", "Tokens Out", "tokens", cur.tokens_out, lp.tokens_out,
                 details={"thinking_tokens": cur.out_thinking, "answer_tokens": cur.out_answer,
                          "thinking_share_pct": cur.thinking_share}),
            card("cost_per_active_user", "Cost / Active User", "usd",
                 ratio(cur.cost, cur.users), ratio(lp.cost, lp.users)),
        ]
        secondary = [
            card("avg_cost_per_conversation", "Avg Cost / Conversation", "usd",
                 ratio(cur.cost, cur.conversations), ratio(lp.cost, lp.conversations),
                 details={"conversations": cur.conversations}),
            card("llm_calls", "LLM Calls", "count", cur.calls, lp.calls),
            card("failed_calls", "Failed Calls", "count", cur.failed, lp.failed,
                 details={"failed_pct": cur.failed_pct}),
            card("calls_per_question", "Calls / Question", "ratio",
                 ratio(cur.calls, cur.questions), ratio(lp.calls, lp.questions)),
            card("avg_tokens_per_question", "Avg Tokens / Question", "tokens",
                 ratio(cur.total_tokens, cur.questions), ratio(lp.total_tokens, lp.questions),
                 details={"avg_input_tokens": ratio(cur.tokens_in, cur.questions),
                          "avg_output_tokens": ratio(cur.tokens_out, cur.questions)}),
            card("cache_hit_rate", "Cache Hit Rate", "percent", cur.cache_hit_rate, lp.cache_hit_rate, rate=True),
            card("thinking_share", "Thinking Share", "percent", cur.thinking_share, lp.thinking_share, rate=True),
        ]
        return schemas.CostKpisResponse(
            filters=f.applied(),
            primary=primary,
            secondary=secondary,
            month_projection=self.month_projection(f),
        )

    def cost_trends(self, f: AnalyticsFilters) -> schemas.CostTrendsResponse:
        rows = self._calls_query(
            f,
            f"SELECT date(local_ts) AS day, model, MAX(provider) AS provider, COALESCE(SUM(cost), 0) AS cost, "
            f"COALESCE(SUM({_UNPRICED}), 0) AS unpriced FROM calls GROUP BY day, model",
        )
        per_day: dict[date, dict[str, float]] = {}
        model_cost: dict[str, float] = {}
        model_provider: dict[str, str] = {}
        model_unpriced: dict[str, int] = {}
        for row in rows:
            model_provider[row["model"]] = row["provider"]
            model_unpriced[row["model"]] = model_unpriced.get(row["model"], 0) + row["unpriced"]
            per_day.setdefault(date.fromisoformat(row["day"]), {})[row["model"]] = row["cost"]
            model_cost[row["model"]] = model_cost.get(row["model"], 0.0) + row["cost"]
        models = sorted(model_cost, key=lambda m: (-model_cost[m], m))

        daily: list[schemas.DailyCostPoint] = []
        weekday_total = weekend_total = 0.0
        weekday_days = weekend_days = 0
        peak: tuple[date, float] | None = None
        for d in f.date_range():
            costs = per_day.get(d, {})
            total = sum(costs.values())
            daily.append(
                schemas.DailyCostPoint(
                    date=d,
                    total_cost_usd=_round(total) or 0.0,
                    by_model={m: _round(costs.get(m, 0.0)) or 0.0 for m in models},
                )
            )
            if d.weekday() in WEEKEND_DAYS:
                weekend_total += total
                weekend_days += 1
            else:
                weekday_total += total
                weekday_days += 1
            if total > 0 and (peak is None or total > peak[1]):
                peak = (d, total)

        return schemas.CostTrendsResponse(
            filters=f.applied(),
            models=[
                schemas.ModelInfo(
                    model=m, family=model_family(m), priced=model_unpriced.get(m, 0) == 0, provider=model_provider.get(m)
                )
                for m in models
            ],
            daily=daily,
            summary=schemas.CostTrendSummary(
                weekday_avg_cost_usd=_round(ratio(weekday_total, weekday_days)) or 0.0,
                weekend_avg_cost_usd=_round(ratio(weekend_total, weekend_days)) or 0.0,
                weekday_days=weekday_days,
                weekend_days=weekend_days,
                peak_date=peak[0] if peak else None,
                peak_cost_usd=_round(peak[1]) if peak else None,
            ),
        )

    def model_mix(self, f: AnalyticsFilters) -> schemas.ModelMixResponse:
        rows = self._calls_query(
            f,
            f"""
            SELECT model,
                   MAX(provider) AS provider,
                   group_concat(DISTINCT requested_model) AS requested,
                   COUNT(*) AS calls,
                   COALESCE(SUM({_FAILED}), 0) AS failed,
                   COALESCE(SUM({_UNPRICED}), 0) AS unpriced,
                   COALESCE(SUM(in_uncached + in_cached), 0) AS tokens_in,
                   COALESCE(SUM(out_thinking + out_answer), 0) AS tokens_out,
                   COALESCE(SUM({_TOKENS}), 0) AS tokens,
                   COALESCE(SUM(cost), 0) AS cost
            FROM calls
            GROUP BY model
            ORDER BY cost DESC, calls DESC, model ASC
            """,
        )
        total_calls = sum(r["calls"] for r in rows)
        total_cost = sum(r["cost"] for r in rows)
        mix = [
            schemas.ModelMixRow(
                model=r["model"],
                family=model_family(r["model"]),
                priced=r["unpriced"] == 0,
                provider=r["provider"],
                requested_models=sorted(set((r["requested"] or "").split(",")) - {""}),
                unpriced_calls=r["unpriced"],
                tokens_in=r["tokens_in"],
                tokens_out=r["tokens_out"],
                current_price=current_price(r["model"], r["provider"]),
                calls=r["calls"],
                failed_calls=r["failed"],
                total_tokens=r["tokens"],
                cost_usd=_round(r["cost"]) or 0.0,
                calls_share_pct=_round(percent(r["calls"], total_calls), 2) or 0.0,
                cost_share_pct=_round(percent(r["cost"], total_cost), 2) or 0.0,
                avg_cost_per_call_usd=_round(ratio(r["cost"], r["calls"])),
            )
            for r in rows
        ]
        return schemas.ModelMixResponse(
            filters=f.applied(),
            total_calls=total_calls,
            total_cost_usd=_round(total_cost) or 0.0,
            rows=mix,
            insight=model_mix_insight(mix, total_cost),
        )

    def pipeline_steps(self, f: AnalyticsFilters) -> schemas.PipelineStepsResponse:
        rows = self._calls_query(
            f,
            f"""
            SELECT step_name,
                   model,
                   MAX(provider) AS provider,
                   group_concat(DISTINCT requested_model) AS requested,
                   COUNT(*) AS calls,
                   COALESCE(SUM({_FAILED}), 0) AS failed,
                   COALESCE(SUM({_SUCCEEDED}), 0) AS succeeded,
                   COALESCE(SUM(in_uncached + in_cached), 0) AS tokens_in,
                   COALESCE(SUM(out_thinking + out_answer), 0) AS tokens_out,
                   COALESCE(SUM(cost), 0) AS cost
            FROM calls
            GROUP BY step_name, model
            ORDER BY cost DESC, calls DESC, step_name ASC, model ASC
            """,
        )
        total_cost = sum(r["cost"] for r in rows)
        return schemas.PipelineStepsResponse(
            filters=f.applied(),
            total_cost_usd=_round(total_cost) or 0.0,
            rows=[
                schemas.PipelineStepRow(
                    step_name=r["step_name"],
                    label=STEP_LABELS.get(r["step_name"], r["step_name"].replace("_", " ").capitalize()),
                    model=r["model"],
                    provider=r["provider"],
                    requested_models=sorted(set((r["requested"] or "").split(",")) - {""}),
                    calls=r["calls"],
                    failed_calls=r["failed"],
                    avg_input_tokens=_round(ratio(r["tokens_in"], r["succeeded"]), 2),
                    avg_output_tokens=_round(ratio(r["tokens_out"], r["succeeded"]), 2),
                    cost_usd=_round(r["cost"]) or 0.0,
                    cost_share_pct=_round(percent(r["cost"], total_cost), 2) or 0.0,
                )
                for r in rows
            ],
        )

    def model_routing(self, f: AnalyticsFilters) -> schemas.ModelRoutingResponse:
        """Requested model -> answering model, with calls and cost on each path."""
        rows = self._calls_query(
            f,
            f"""
            SELECT provider,
                   requested_model,
                   model AS response_model,
                   MAX(rerouted) AS rerouted,
                   COUNT(*) AS calls,
                   COALESCE(SUM({_FAILED}), 0) AS failed,
                   COALESCE(SUM({_UNPRICED}), 0) AS unpriced,
                   COALESCE(SUM(in_uncached + in_cached), 0) AS tokens_in,
                   COALESCE(SUM(out_thinking + out_answer), 0) AS tokens_out,
                   COALESCE(SUM(cost), 0) AS cost,
                   MIN(created_at) AS first_seen,
                   MAX(created_at) AS last_seen
            FROM calls
            GROUP BY provider, requested_model, response_model
            ORDER BY cost DESC, calls DESC, requested_model, response_model
            """,
        )
        total_calls = sum(r["calls"] for r in rows)
        total_cost = sum(r["cost"] for r in rows)
        out = [
            schemas.ModelRoutingRow(
                provider=r["provider"],
                requested_model=r["requested_model"] or "",
                response_model=r["response_model"] or "",
                rerouted=bool(r["rerouted"]),
                calls=r["calls"],
                failed_calls=r["failed"],
                unpriced_calls=r["unpriced"],
                tokens_in=r["tokens_in"],
                tokens_out=r["tokens_out"],
                cost_usd=_round(r["cost"]) or 0.0,
                cost_share_pct=_round(percent(r["cost"], total_cost), 2) or 0.0,
                first_seen=r["first_seen"],
                last_seen=r["last_seen"],
                current_price=current_price(r["response_model"], r["provider"]),
            )
            for r in rows
        ]
        rerouted = [r for r in out if r.rerouted]
        unpriced = sum(r.unpriced_calls for r in out)
        return schemas.ModelRoutingResponse(
            filters=f.applied(),
            total_calls=total_calls,
            rerouted_calls=sum(r.calls for r in rerouted),
            rerouted_cost_usd=_round(sum(r.cost_usd for r in rerouted)) or 0.0,
            unpriced_calls=unpriced,
            rows=out,
            insight=model_routing_insight(out, unpriced),
        )

    def token_composition(self, f: AnalyticsFilters) -> schemas.TokenCompositionResponse:
        t = self.cost_totals(f)
        parts = [
            ("input_uncached", "Input (uncached)", t.in_uncached),
            ("input_cached", "Input (cached)", t.in_cached),
            ("output_thinking", "Output (thinking)", t.out_thinking),
            ("output_answer", "Output (visible answer)", t.out_answer),
        ]
        questions = {
            r["department"]: r["questions"]
            for r in self._query(
                f,
                "SELECT COALESCE(NULLIF(department, ''), :unknown) AS department, COUNT(*) AS questions "
                "FROM f GROUP BY 1",
                {"unknown": UNKNOWN_LABEL},
            )
        }
        costs = {
            r["department"]: r["cost"]
            for r in self._calls_query(
                f,
                "SELECT COALESCE(NULLIF(department, ''), :unknown) AS department, COALESCE(SUM(cost), 0) AS cost "
                "FROM calls GROUP BY 1",
                {"unknown": UNKNOWN_LABEL},
            )
        }
        departments = sorted(questions, key=lambda d: (-costs.get(d, 0.0), -questions[d], d))
        return schemas.TokenCompositionResponse(
            filters=f.applied(),
            total_tokens=t.total_tokens,
            parts=[
                schemas.TokenPart(part=key, label=label, tokens=tokens, share_pct=_round(percent(tokens, t.total_tokens), 2) or 0.0)
                for key, label, tokens in parts
            ],
            by_department=[
                schemas.DepartmentCostRow(
                    department=d,
                    questions=questions[d],
                    total_cost_usd=_round(costs.get(d, 0.0)) or 0.0,
                    avg_cost_per_question_usd=_round(ratio(costs.get(d, 0.0), questions[d])),
                )
                for d in departments
            ],
        )

    def expensive_questions(self, f: AnalyticsFilters, *, limit: int = 10) -> schemas.ExpensiveQuestionsResponse:
        top = self._query(
            f,
            """
            SELECT turn_id, local_ts, user_name, user_email, user_id, question_text,
                   subject_area, has_sql_repaired, status, cost
            FROM f
            ORDER BY cost DESC, total_tokens DESC, local_ts DESC
            LIMIT :limit
            """,
            {"limit": limit},
        )
        ids = json.dumps([r["turn_id"] for r in top])
        steps = {
            r[0]: r[1]
            for r in self._conn.execute(
                "SELECT turn_id, COUNT(*) FROM chatbot_step_analytics "
                "WHERE turn_id IN (SELECT value FROM json_each(:ids)) GROUP BY turn_id",
                {"ids": ids},
            )
        }
        tokens = {
            r["turn_id"]: r["tokens"]
            for r in self._calls_query(
                f,
                f"SELECT turn_id, COALESCE(SUM({_TOKENS}), 0) AS tokens FROM calls "
                "WHERE turn_id IN (SELECT value FROM json_each(:ids)) GROUP BY turn_id",
                {"ids": ids},
            )
        }
        return schemas.ExpensiveQuestionsResponse(
            filters=f.applied(),
            limit=limit,
            rows=[
                schemas.ExpensiveQuestionRow(
                    turn_id=r["turn_id"],
                    timestamp=r["local_ts"],
                    user_name=r["user_name"] or r["user_email"] or r["user_id"],
                    question=r["question_text"] or "",
                    badges=[SQL_REPAIRED_BADGE] if r["has_sql_repaired"] else [],
                    status=r["status"],
                    steps=steps.get(r["turn_id"], 0),
                    tokens=tokens.get(r["turn_id"], 0),
                    cost_usd=_round(r["cost"]) or 0.0,
                )
                for r in top
            ],
        )


def model_routing_insight(rows: list[schemas.ModelRoutingRow], unpriced: int) -> str:
    if not rows:
        return "No LLM calls in this period."
    parts = []
    for r in (r for r in rows if r.rerouted):
        parts.append(
            f"{r.requested_model} was served by {r.response_model} for {r.calls} calls "
            f"(${r.cost_usd:.4f}, priced at {r.response_model})."
        )
    if not parts:
        parts.append("Every call was answered by the model that was requested.")
    if unpriced:
        missing = sorted({r.response_model for r in rows if r.unpriced_calls})
        parts.append(
            f"{unpriced} calls on {', '.join(missing)} have no price yet; add one and their cost is filled in automatically."
        )
    return " ".join(parts)


def model_mix_insight(rows: list[schemas.ModelMixRow], total_cost: float) -> str:
    """One-sentence summary of how calls and cost split across models."""
    if not rows:
        return "No LLM calls in this period."
    unpriced = [r.model for r in rows if not r.priced and r.calls]
    unpriced_note = (
        f" No price yet for {', '.join(unpriced)}, so {'its' if len(unpriced) == 1 else 'their'} cost shows as $0"
        " until a price is added (calls are repriced automatically)."
        if unpriced
        else ""
    )
    if total_cost <= 0:
        return f"{sum(r.calls for r in rows)} LLM calls with no recorded cost.{unpriced_note}"
    top = max(rows, key=lambda r: (r.cost_share_pct, r.calls))
    text = f"{top.model} accounts for {top.cost_share_pct:.0f}% of LLM cost from {top.calls_share_pct:.0f}% of calls."
    busiest = max(rows, key=lambda r: (r.calls_share_pct, -r.cost_share_pct))
    if busiest.model != top.model:
        text += f" {busiest.model} handles {busiest.calls_share_pct:.0f}% of calls for {busiest.cost_share_pct:.0f}% of cost."
    return text + unpriced_note
