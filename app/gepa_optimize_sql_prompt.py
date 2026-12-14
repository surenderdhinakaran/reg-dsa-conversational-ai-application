"""GEPA-style reflective/genetic optimizer for SQL_PROMPT.

Not part of the request-serving app; a standalone tool. Lives here rather than
scripts/ only because that directory wasn't writable when this was created --
feel free to `mv app/gepa_optimize_sql_prompt.py scripts/` and drop the
sys.path bootstrap import at the call site if you'd rather keep it with the
other one-off tools.

Implements the core GEPA loop (https://arxiv.org/abs/2507.19457) adapted to this
repo: reflective mutation of a text prompt driven by natural-language failure
feedback, plus Pareto-frontier selection over a population of candidate prompts,
instead of a single scalar reward.

What this does NOT do, by design:
  - No Snowflake execution. Candidates are scored on SQL *validity and rule
    compliance* (validators.validate_sql + heuristic checks mined from real
    judged failures in jsons/final_report.csv), not on live query results.
  - No Qdrant/Redis dependency. example_context and hierarchy_filters are left
    empty for every rollout, so the only variable under test is SQL_PROMPT's own
    instruction text (matching what generate_sql's system message contains
    before schema/examples/filters are appended).

What this DOES do, and what it costs:
  - Each iteration makes exactly one reflection LLM call (to mutate a parent
    prompt) plus one generation LLM call per item in the validation set (to
    score the new candidate). With the defaults below that's roughly
    (iterations + 1) * val_size generation calls, e.g. 5 * 24 = 120, plus a
    handful of reflection calls. Every call goes to your configured
    GEMINI_COMPLEX_MODEL via the real app.llm.get_pro_llm client -- this spends
    real API budget. Use --dry-run first to sanity check the harness without
    calling anything, and tune --iterations/--val-size/--minibatch-size to
    control cost.

Usage:
    python -m app.gepa_optimize_sql_prompt --dry-run
    python -m app.gepa_optimize_sql_prompt --iterations 4 --val-size 24
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.prompts import ChatPromptTemplate

from app.config import Settings
from app.llm import get_pro_llm
from app.utils import resolve_path_within
from app.models import SQLGenerationResult
from app.prompts import SQL_PROMPT
from app.schema_loader import build_compact_schema_context, load_schema_from_file
from app.utils import extract_json
from app.validators import validate_sql

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("gepa_sql_prompt")

DEFAULT_REPORT_CSV = ROOT / "jsons" / "final_report.csv"
DEFAULT_USER_EMAIL = "Test.PBI@redingtongroup.com"

GEO_WORDS = r"(?:KSA|UAE|SAUDI|SAUDI\s+ARABIA|INDIA|QATAR|OMAN|BAHRAIN|KUWAIT|EGYPT|UK|USA)"
DIMENSION_WORDS = {
    "sbu": "SBU",
    "bu": "MISBUSINESSUNIT",
    "brand": "BUSINESSBRAND",
    "category": "CATEGORY",
    "gtm": "GTM_DESC",
    "subgtm": "SUBGTM_DESC",
    "customer": "CUSTOMERNAME",
    "product": "PRODUCT",
    "productgroup": "PRODUCTGROUP",
}
GEO_DIMENSION_RE = re.compile(
    rf"\b{GEO_WORDS}\s+({'|'.join(DIMENSION_WORDS)})s?\b", re.IGNORECASE
)
LATEST_PERIOD_RE = re.compile(
    r"\b(latest|most\s+recent)\b.*\b(financial\s+year|fiscal\s+year|\bfy\b|year|quarter|month)\b",
    re.IGNORECASE,
)
CONSISTENCY_RE = re.compile(r"\b(consistently|always|every)\b", re.IGNORECASE)
MULTI_DIM_RE = re.compile(
    r"\b(\w+)\s+(?:within|correlated with|aligned with)\s+(?:the\s+)?(?:strongest\s+|same\s+)?(\w+)",
    re.IGNORECASE,
)


@dataclass
class Example:
    question: str
    prior_sql: str
    sql_correctness: str
    reasoning: str
    pass_fail: str


@dataclass
class Candidate:
    prompt_text: str
    parent: int | None
    scores: dict[str, float] = field(default_factory=dict)
    details: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def mean_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(self.scores.values()) / len(self.scores)


def load_examples(csv_path: Path) -> list[Example]:
    examples: list[Example] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            question = (row.get("Question") or "").strip()
            if not question:
                continue
            examples.append(
                Example(
                    question=question,
                    prior_sql=(row.get("Generated SQL") or "").strip(),
                    sql_correctness=(row.get("SQL Correctness") or "").strip(),
                    reasoning=(row.get("SQL Correctness Reasoning") or "").strip(),
                    pass_fail=(row.get("Pass/Fail") or "").strip(),
                )
            )
    return examples


def build_validation_set(examples: list[Example], val_size: int, seed: int) -> list[Example]:
    failures = [e for e in examples if e.sql_correctness.lower() == "incorrect"]
    passing = [e for e in examples if e.sql_correctness.lower() == "correct"]
    rng = random.Random(seed)
    rng.shuffle(passing)
    remaining = max(0, val_size - len(failures))
    return failures + passing[:remaining]


def heuristic_checks(question: str, sql: str) -> dict[str, bool]:
    """Deterministic, regex-based checks mirroring the 4 failure patterns mined
    from jsons/final_report.csv. Best-effort signals, not ground truth -- combine
    with validate_sql and, ideally, a real judged re-run before trusting a winner.
    """
    results: dict[str, bool] = {}
    sql_upper = sql.upper()

    geo_match = GEO_DIMENSION_RE.search(question)
    if geo_match:
        dim_col = DIMENSION_WORDS[geo_match.group(1).lower()]
        has_dim = bool(re.search(rf"\bGROUP\s+BY\b[^;]*\b{dim_col}\b", sql_upper))
        has_geo_filter = bool(re.search(r"\b(COUNTRYNAME|REGION_CLUSTER)\b\s*(=|IN)", sql_upper))
        results["geo_dimension"] = has_dim and has_geo_filter

    if LATEST_PERIOD_RE.search(question):
        results["latest_period_single"] = bool(
            re.search(r"LIMIT\s+1\b", sql_upper) or re.search(r"MAX\s*\(", sql_upper)
        )

    if CONSISTENCY_RE.search(question):
        having_clauses = re.findall(r"HAVING\s+[^;]+", sql_upper)
        results["consistency_window"] = any(
            "COUNT(*) >" not in clause or "COUNT(*) =" in clause for clause in having_clauses
        ) if having_clauses else False

    multi_match = MULTI_DIM_RE.search(question)
    if multi_match:
        cols = []
        for token in (multi_match.group(1), multi_match.group(2)):
            col = DIMENSION_WORDS.get(token.lower())
            if col:
                cols.append(col)
        if len(cols) == 2:
            results["multi_dimension"] = all(
                bool(re.search(rf"\b{col}\b", sql_upper)) for col in cols
            )

    return results


def score_sql(question: str, sql: str, allowed_tables: list[str]) -> tuple[float, dict[str, Any]]:
    valid, error = validate_sql(sql, allowed_tables=allowed_tables)
    checks = heuristic_checks(question, sql)
    parts = [1.0 if valid else 0.0]
    parts.extend(1.0 if ok else 0.0 for ok in checks.values())
    score = sum(parts) / len(parts) if parts else 0.0
    return score, {"valid": valid, "error": error, "checks": checks, "sql": sql}


def generate_sql_for_prompt(
    prompt_text: str,
    question: str,
    schema_context: str,
    user_email: str,
    llm: Any,
) -> str:
    template = ChatPromptTemplate.from_messages(
        [
            ("system", prompt_text + "\n\nSchema:\n{schema_context}"),
            (
                "human",
                "Question: {question}\nUser Email: {user_email}\nSelected Company: \n"
                "Forecast Metric: \nForecast Horizon Years: \nRecommendation Years: \n"
                "Hierarchy Filters: {{}}\nExamples:\n\nPrevious SQL: ",
            ),
        ]
    )
    messages = template.format_messages(
        question=question, user_email=user_email, schema_context=schema_context
    )
    response = llm.invoke(messages)
    content = response.content if hasattr(response, "content") else str(response)
    try:
        data = extract_json(content)
        parsed = SQLGenerationResult.model_validate(data)
        return parsed.sql
    except Exception:
        return content.strip()


def score_candidate(
    prompt_text: str,
    validation_set: list[Example],
    schema_context: str,
    allowed_tables: list[str],
    user_email: str,
    llm: Any,
    dry_run: bool,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    scores: dict[str, float] = {}
    details: dict[str, dict[str, Any]] = {}
    for ex in validation_set:
        if dry_run:
            sql = ex.prior_sql
        else:
            sql = generate_sql_for_prompt(prompt_text, ex.question, schema_context, user_email, llm)
        score, detail = score_sql(ex.question, sql, allowed_tables)
        scores[ex.question] = score
        details[ex.question] = detail
    return scores, details


REFLECTION_INSTRUCTIONS = """You are improving a system prompt for a text-to-SQL assistant.
Below is the CURRENT PROMPT, followed by concrete cases where SQL generated under this prompt
was judged INCORRECT, with the reason why.

Your job: rewrite the prompt to fix these specific failures, without removing or contradicting
any existing rule that is not implicated in a failure below. Keep the same overall structure and
formatting style (a "Rules:" bullet list, a self-check section, the closing "Return JSON with
keys: sql, assumptions" line). Output ONLY the full revised prompt text as a JSON object:
{{"prompt": "<full revised prompt text>"}}

CURRENT PROMPT:
---
{current_prompt}
---

FAILING CASES:
{failure_block}
"""


def reflect_and_mutate(parent: Candidate, failing: list[tuple[Example, dict[str, Any]]], llm: Any) -> str:
    failure_lines = []
    for ex, detail in failing:
        failed_checks = [name for name, ok in detail.get("checks", {}).items() if not ok]
        failure_lines.append(
            f"- Question: {ex.question}\n"
            f"  Generated SQL:\n{detail.get('sql', '')}\n"
            f"  Structural error: {detail.get('error') or 'none'}\n"
            f"  Failed heuristic checks: {', '.join(failed_checks) or 'none'}\n"
            f"  Prior judged reasoning: {ex.reasoning or 'n/a'}"
        )
    prompt = REFLECTION_INSTRUCTIONS.format(
        current_prompt=parent.prompt_text, failure_block="\n\n".join(failure_lines)
    )
    response = llm.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)
    data = extract_json(content)
    new_prompt = str(data.get("prompt") or "").strip()
    if not new_prompt:
        raise ValueError("Reflection LLM returned no prompt text")
    return new_prompt


def pareto_frontier(population: list[Candidate], validation_set: list[Example]) -> list[int]:
    questions = [ex.question for ex in validation_set]
    frontier: list[int] = []
    for i, cand_i in enumerate(population):
        vec_i = [cand_i.scores.get(q, 0.0) for q in questions]
        dominated = False
        for j, cand_j in enumerate(population):
            if i == j:
                continue
            vec_j = [cand_j.scores.get(q, 0.0) for q in questions]
            if all(b >= a for a, b in zip(vec_i, vec_j)) and any(b > a for a, b in zip(vec_i, vec_j)):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def run(args: argparse.Namespace) -> None:
    settings = Settings()
    schema_tables = load_schema_from_file(settings.schema_file)
    allowed_tables = [
        (t.get("table") or t.get("name") or "").strip() for t in schema_tables if t.get("table") or t.get("name")
    ]
    schema_context = build_compact_schema_context(
        schema_tables, settings.snowflake_database, settings.snowflake_schema
    )

    examples = load_examples(resolve_path_within(ROOT, args.report_csv))
    validation_set = build_validation_set(examples, args.val_size, args.seed)
    logger.info(
        "Loaded %d examples, validation set = %d (failures=%d)",
        len(examples),
        len(validation_set),
        sum(1 for e in validation_set if e.sql_correctness.lower() == "incorrect"),
    )

    llm = None if args.dry_run else get_pro_llm(settings)
    reflection_llm = llm

    base = Candidate(prompt_text=SQL_PROMPT, parent=None)
    base.scores, base.details = score_candidate(
        base.prompt_text, validation_set, schema_context, allowed_tables, args.user_email, llm, args.dry_run
    )
    population = [base]
    logger.info("Base prompt mean score: %.3f", base.mean_score)

    for iteration in range(1, args.iterations + 1):
        frontier = pareto_frontier(population, validation_set)
        parent_idx = max(frontier, key=lambda i: population[i].mean_score)
        parent = population[parent_idx]
        logger.info(
            "Iteration %d: frontier=%s parent=%d (mean=%.3f)",
            iteration, frontier, parent_idx, parent.mean_score,
        )

        low_scoring = sorted(
            ((ex, parent.details[ex.question]) for ex in validation_set if parent.scores[ex.question] < 1.0),
            key=lambda pair: parent.scores[pair[0].question],
        )[: args.minibatch_size]

        if not low_scoring:
            logger.info("Parent already perfect on validation set; stopping early.")
            break

        if args.dry_run:
            logger.info("[dry-run] would reflect on %d failing examples and mutate prompt", len(low_scoring))
            break

        try:
            new_prompt_text = reflect_and_mutate(parent, low_scoring, reflection_llm)
        except Exception as exc:
            logger.warning("Reflection failed on iteration %d: %s", iteration, exc)
            continue

        child = Candidate(prompt_text=new_prompt_text, parent=parent_idx)
        child.scores, child.details = score_candidate(
            child.prompt_text, validation_set, schema_context, allowed_tables, args.user_email, llm, args.dry_run
        )
        population.append(child)
        logger.info("Iteration %d: child mean score = %.3f", iteration, child.mean_score)

    best = max(population, key=lambda c: c.mean_score)
    out_dir = resolve_path_within(ROOT, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "best_prompt.txt").write_text(best.prompt_text, encoding="utf-8")
    report = {
        "base_mean_score": population[0].mean_score,
        "best_mean_score": best.mean_score,
        "best_is_base": best is population[0],
        "population": [
            {"parent": c.parent, "mean_score": c.mean_score, "scores": c.scores}
            for c in population
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Done. base=%.3f best=%.3f (%s) -> %s",
        population[0].mean_score,
        best.mean_score,
        "base itself" if best is population[0] else "mutated candidate",
        out_dir,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report-csv", default=str(DEFAULT_REPORT_CSV))
    parser.add_argument("--user-email", default=DEFAULT_USER_EMAIL)
    parser.add_argument("--val-size", type=int, default=24, help="Validation examples scored per candidate")
    parser.add_argument("--minibatch-size", type=int, default=8, help="Worst-scoring examples shown to reflection")
    parser.add_argument("--iterations", type=int, default=4, help="Reflective mutation rounds")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "gepa_runs" / "latest"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the harness without any LLM calls (reuses prior_sql, skips mutation) to sanity-check plumbing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
