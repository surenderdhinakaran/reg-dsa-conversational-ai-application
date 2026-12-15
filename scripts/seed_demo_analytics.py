"""Fill an analytics database with realistic SAMPLE chat turns for demos.

Everything this script writes is synthetic: employee names, emails, questions,
answers and SQL are made up. Department and country are filled in to show how
the dashboard looks once a user directory is connected (production leaves them
empty today; see app/analytics/user_directory.py).

Costs use DEMO_PRICES below - approximate published Gemini list prices typed in
for the demo only. The running service never uses these numbers: it reads live
prices from the Cloud Billing Catalog API.

Usage:
    python scripts/seed_demo_analytics.py --db data/demo/chat_history_demo.db --days 120
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analytics.schema import ensure_analytics_schema  # noqa: E402
from app.analytics.store import write_turn  # noqa: E402

# DEMO ONLY: USD per 1M tokens (input, cached input, output).
DEMO_PRICES = {
    "gemini-2.5-flash": (0.30, 0.03, 2.50),
    "gemini-2.5-pro": (1.25, 0.125, 10.00),
}

FIRST = ["Aisha", "Omar", "Priya", "Rahul", "Fatima", "Khalid", "Meera", "Arjun", "Sara", "Yousef", "Lina",
         "Vikram", "Noura", "Hassan", "Deepa", "Tariq", "Ananya", "Faisal", "Reem", "Karthik", "Mariam", "Imran",
         "Sneha", "Ali", "Divya", "Zain", "Leila", "Naveen"]
LAST = ["Rahman", "Haddad", "Nair", "Sharma", "Al Mansoori", "Qureshi", "Iyer", "Menon", "Khan", "Saleh",
        "Pillai", "Farouk", "Reddy", "Aziz"]
DEPARTMENTS = [("Sales", 0.30), ("Finance", 0.18), ("Credit Control", 0.14), ("Supply Chain", 0.14),
               ("Brand Management", 0.16), ("Executive Office", 0.08)]
COUNTRIES = [("UAE", 0.40), ("Saudi Arabia", 0.22), ("Qatar", 0.08), ("Kuwait", 0.07), ("Oman", 0.06),
             ("Egypt", 0.07), ("Kenya", 0.05), ("Nigeria", 0.05)]
SUBJECTS = {
    "SALES_SUMMARY": ["What were net sales by brand for Q3 FY26?", "Top 10 customers by revenue in the UAE this month",
                      "Compare gross margin for HP and Dell last quarter", "Which product groups grew fastest YoY?",
                      "Show monthly net sales trend for Saudi Arabia"],
    "RECEIVABLES_SUMMARY": ["Which customers have overdue receivables above 90 days?",
                            "Total outstanding AR by country", "What is the DSO trend for the last 6 months?"],
    "INVENTORY_SUMMARY": ["Show ageing inventory above 180 days by brand", "Which SKUs have the highest stock value?",
                          "Inventory value by warehouse in Dubai"],
    "VENDORBACKLOG_SUMMARY": ["What is the open vendor backlog for Lenovo?", "Backlog value by expected delivery month"],
    "PAYABLES_SUMMARY": ["Payables due in the next 30 days by vendor", "Top vendors by outstanding payables"],
    "DIO_TABLE": ["What is DIO by product group?", "Which brands have DIO above 60 days?"],
}
FORECAST_QUESTIONS = ["Forecast net sales for next quarter", "Predict FY27 revenue for the Gulf region"]
NON_DATA = ["Hi", "What can you do?", "Thanks!"]

# (step name, model or None, typical input tokens, typical output tokens)
SQL_PIPELINE = [
    ("classify_intent", "gemini-2.5-flash", 1800, 60),
    ("resolve_hierarchy_filters", None, 0, 0),
    ("retrieve_context", None, 0, 0),
    ("generate_sql", "gemini-2.5-pro", 14000, 700),
    ("validate_sql", None, 0, 0),
    ("execute_sql", None, 0, 0),
    ("format_results", None, 0, 0),
    ("generate_answer", "gemini-2.5-flash", 5200, 450),
    ("suggest_followups", "gemini-2.5-flash", 2400, 120),
    ("chart", "gemini-2.5-flash", 3000, 380),
    ("store_history", None, 0, 0),
]


def _weighted(rng: random.Random, options):
    names, weights = zip(*options)
    return rng.choices(names, weights=weights)[0]


def _cost(model, uncached, cached, thinking, answer):
    pin, pcache, pout = DEMO_PRICES[model]
    return (uncached * pin + cached * pcache + (thinking + answer) * pout) / 1_000_000


def _make_users(rng: random.Random, count: int):
    users = []
    names = set()
    while len(users) < count:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name in names:
            continue
        names.add(name)
        email = name.lower().replace(" ", ".") + "@demo-redington.example"
        users.append({
            "name": name,
            "email": email,
            "department": _weighted(rng, DEPARTMENTS),
            "country": _weighted(rng, COUNTRIES),
            "activity": rng.paretovariate(1.3),  # a few heavy users, many light ones
        })
    return users


def _llm_step(rng, order, name, model, base_in, base_out, created_at, turn_id, *, failed=False):
    uncached = int(base_in * rng.uniform(0.6, 1.5))
    cached = int(uncached * rng.uniform(0.0, 0.6)) if model == "gemini-2.5-pro" else 0
    uncached -= cached
    thinking = int(base_out * rng.uniform(0.5, 2.5)) if model == "gemini-2.5-pro" else 0
    answer = int(base_out * rng.uniform(0.6, 1.6))
    cost = _cost(model, uncached, cached, thinking, answer)
    latency = rng.uniform(0.6, 2.2) if model == "gemini-2.5-flash" else rng.uniform(3.5, 11.0)
    call = {"model": model, "input_tokens_uncached": uncached, "input_tokens_cached": cached,
            "output_tokens_thinking": thinking, "output_tokens_answer": answer, "cost_usd": cost,
            "priced": True, "latency_seconds": round(latency, 3), "status": "success"}
    return {
        "step_id": uuid.uuid4().hex, "turn_id": turn_id, "step_order": order, "step_name": name,
        "model_name": model, "latency_seconds": round(latency, 4), "input_tokens": uncached + cached,
        "output_tokens": answer, "cached_tokens": cached, "thinking_tokens": thinking, "cost_usd": cost,
        "priced": 1, "step_status": "failed" if failed else "success",
        "error_message": "SQL compilation error: invalid identifier 'NETSALES'" if failed else None,
        "step_detail_json": json.dumps({"llm_calls": [call], "priced": True}), "created_at": created_at,
    }


def _plain_step(rng, order, name, created_at, turn_id):
    latency = rng.uniform(1.5, 6.0) if name == "execute_sql" else rng.uniform(0.01, 0.4)
    return {
        "step_id": uuid.uuid4().hex, "turn_id": turn_id, "step_order": order, "step_name": name,
        "model_name": None, "latency_seconds": round(latency, 4), "input_tokens": 0, "output_tokens": 0,
        "cached_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0, "priced": 1, "step_status": "success",
        "error_message": None, "step_detail_json": None, "created_at": created_at,
    }


def build_turn(rng: random.Random, user: dict, when: datetime, session_id: str):
    turn_id = uuid.uuid4().hex
    created_at = when.isoformat()
    roll = rng.random()
    steps = []
    status, subject, question, sql, answer = "success", None, None, None, None
    repaired = False
    if roll < 0.06:
        question, status = rng.choice(NON_DATA), "non_data"
        steps.append(_llm_step(rng, 1, "classify_intent", "gemini-2.5-flash", 1500, 40, created_at, turn_id))
        steps.append(_llm_step(rng, 2, "non_data", "gemini-2.5-flash", 900, 120, created_at, turn_id))
        answer = "I can answer questions about sales, receivables, inventory, payables and backlog."
    elif roll < 0.11:
        question, subject = rng.choice(FORECAST_QUESTIONS), "Forecast"
        steps.append(_llm_step(rng, 1, "classify_intent", "gemini-2.5-flash", 1800, 60, created_at, turn_id))
        steps.append(_plain_step(rng, 2, "forecast", created_at, turn_id))
        steps.append(_llm_step(rng, 3, "generate_forecast_answer", "gemini-2.5-pro", 6000, 600, created_at, turn_id))
        answer = "Projected net sales for next quarter are AED 1.42B (+6.1% QoQ), 80% interval AED 1.31B-1.53B."
    else:
        view = rng.choice(list(SUBJECTS))
        question = rng.choice(SUBJECTS[view])
        subject = view.replace("_SUMMARY", "").replace("_", " ").title()
        sql = f"SELECT BRAND, SUM(NET_SALES) AS NET_SALES FROM HEXA_DEV.VW_GENAI_{view} GROUP BY BRAND ORDER BY 2 DESC LIMIT 10"
        order = 0
        fail_mode = rng.random()
        for name, model, base_in, base_out in SQL_PIPELINE:
            order += 1
            if model:
                steps.append(_llm_step(rng, order, name, model, base_in, base_out, created_at, turn_id))
            else:
                steps.append(_plain_step(rng, order, name, created_at, turn_id))
            if name == "validate_sql" and fail_mode < 0.12:
                repaired = True
                order += 1
                steps.append(_llm_step(rng, order, "repair_sql", "gemini-2.5-pro", 9000, 500, created_at, turn_id))
        if fail_mode > 0.965:
            status = "error"
            steps[5]["step_status"] = "failed"
            steps[5]["error_message"] = "Snowflake: statement timed out after 60s"
            answer = None
        elif fail_mode > 0.95:
            status = "clarification"
            answer = "Which fiscal year do you mean - FY25 or FY26?"
        else:
            answer = f"Here is the result for: {question} The top brand contributed 24% of the total."
    if rng.random() < 0.012:
        status = "interrupted"
    total_latency = sum(s["latency_seconds"] for s in steps) + rng.uniform(0.2, 1.0)
    uncached = sum(s["input_tokens"] - s["cached_tokens"] for s in steps)
    cached = sum(s["cached_tokens"] for s in steps)
    thinking = sum(s["thinking_tokens"] for s in steps)
    answer_tokens = sum(s["output_tokens"] for s in steps)
    rating = None
    if status == "success" and rng.random() < 0.35:
        rating = 1 if rng.random() < 0.82 else 0
    elif status in ("error", "clarification") and rng.random() < 0.4:
        rating = 0
    turn = {
        "turn_id": turn_id, "session_id": session_id, "user_id": user["email"], "user_name": user["name"],
        "user_email": user["email"], "department": user["department"], "work_country": user["country"],
        "question_text": question, "subject_area": subject, "status": status, "has_sql_repaired": int(repaired),
        "is_follow_up": int(rng.random() < 0.18), "total_latency_seconds": round(total_latency, 4),
        "total_tokens": uncached + cached + thinking + answer_tokens, "input_tokens_uncached": uncached,
        "input_tokens_cached": cached, "output_tokens_thinking": thinking, "output_tokens_answer": answer_tokens,
        "total_cost_usd": sum(s["cost_usd"] for s in steps), "user_rating": rating, "created_at": created_at,
        "generated_sql": sql, "answer_text": answer,
    }
    return turn, steps


def seed(db_path: str, days: int, users: int, seed_value: int) -> int:
    rng = random.Random(seed_value)
    ensure_analytics_schema(db_path)
    people = _make_users(rng, users)
    now = datetime.now(UTC)
    written = 0
    for day in range(days, -1, -1):
        date = now - timedelta(days=day)
        growth = 0.45 + 0.55 * (days - day) / max(1, days)  # adoption grows over time
        weekday = date.weekday()
        weekend = weekday in (4, 5)  # Friday/Saturday are quieter in the Gulf
        for user in people:
            expected = user["activity"] * growth * (0.25 if weekend else 1.0) * 0.9
            sessions = min(4, int(rng.expovariate(1 / expected))) if expected > 0.05 else 0
            for _ in range(sessions):
                session_id = uuid.uuid4().hex[:16]
                hour = min(23, max(6, int(rng.gauss(12, 3))))  # local working hours
                start = date.replace(hour=hour, minute=rng.randint(0, 59), second=rng.randint(0, 59), microsecond=0)
                start -= timedelta(hours=4)  # store UTC (Gulf time is UTC+4)
                if start > now:
                    continue
                for q in range(rng.randint(1, 4)):
                    when = start + timedelta(minutes=2 * q)
                    turn, steps = build_turn(rng, user, when, session_id)
                    write_turn(db_path, turn, steps)
                    written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default="data/demo/chat_history_demo.db")
    parser.add_argument("--days", type=int, default=120)
    parser.add_argument("--users", type=int, default=28)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reset", action="store_true", help="Delete the database file first.")
    args = parser.parse_args()
    path = Path(args.db)
    if args.reset and path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(path) + suffix).unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = seed(str(path), args.days, args.users, args.seed)
    print(f"Seeded {count} sample turns into {path}")


if __name__ == "__main__":
    main()
