"""Run the real chatbot API for a local analytics demo, without Snowflake or Gemini.

DEMO ONLY. What is real and what is simulated:

Real (production code paths): /auth/login (optional Azure AD check),
/auth/refresh, every /analytics route, /feedback, the telemetry tracker, the
crash-safe journal, the SQLite writer, repricing and /analytics/pricing/status.

Simulated:
- The access-table lookup at login accepts any email ending in DEMO_DOMAIN.
- The LangGraph pipeline is replaced by a short fake turn that runs the real
  tracker with made-up token counts, so /chat, /chat/stream and /chat/jobs
  produce real analytics rows and a turn_id you can rate.
- Optional ``--demo-prices-after N``: N seconds after startup, install
  approximate published Gemini list prices into the in-memory price book, to
  show unpriced steps being repriced. Production gets prices only from the
  Cloud Billing Catalog API.

    python scripts/run_analytics_demo.py --db data/demo/chat_history_demo.db --port 8000
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEMO_DOMAIN = "@demo-redington.example"


def _fake_pipeline_module() -> types.ModuleType:
    from app.analytics.pricing.book import TokenUsage
    from app.analytics.tracker import TurnTelemetryTracker, _current_step, record_llm_usage

    steps = [
        ("classify_intent", "gemini-2.5-flash", 1800, 60, 0.6),
        ("retrieve_context", None, 0, 0, 0.2),
        ("generate_sql", "gemini-2.5-pro", 14000, 700, 2.5),
        ("execute_sql", None, 0, 0, 1.0),
        ("generate_answer", "gemini-2.5-flash", 5200, 450, 0.8),
    ]

    def _run(question: str, session_id: str, user_email: str | None):
        tracker = TurnTelemetryTracker(question=question, session_id=session_id, user_email=user_email)
        for name, model, tokens_in, tokens_out, seconds in steps:
            yield {"stage": "status", "step": name, "label": name.replace("_", " ").title()}
            step = tracker.start_step(name)
            token = _current_step.set(step)
            try:
                time.sleep(seconds * random.uniform(0.3, 0.6))
                if model:
                    record_llm_usage(model, TokenUsage(input_uncached=tokens_in, output_answer=tokens_out))
            finally:
                _current_step.reset(token)
            sql = "SELECT BRAND, SUM(NET_SALES) FROM HEXA_DEV.VW_GENAI_SALES_SUMMARY GROUP BY 1" if name == "generate_sql" else None
            tracker.end_step(step, result={"sql": sql} if sql else {})
        answer = f"(Demo answer) {question} -> top brand contributed 24% of net sales."
        tracker.observe_state({"answer": answer, "intent": "data"})
        tracker.finish({})
        yield {"stage": "answer", "answer": answer, "from_history": False}
        yield {"stage": "done", "turn_id": tracker.turn_id}

    def run_text2sql_stream(question, session_id="default", user_email=None, company_name=None):
        yield from _run(question, session_id, user_email)

    def run_text2sql(question, session_id="default", user_email=None, company_name=None):
        result = {}
        for event in _run(question, session_id, user_email):
            if event["stage"] == "answer":
                result["answer"] = event["answer"]
            if event["stage"] == "done":
                result["turn_id"] = event["turn_id"]
        return result

    module = types.ModuleType("app.pipeline")
    module.run_text2sql = run_text2sql
    module.run_text2sql_stream = run_text2sql_stream
    return module


def _install_stubs() -> None:
    sys.modules["app.pipeline"] = _fake_pipeline_module()
    for name, attrs in {
        "app.filter_value_resolver": {"FILTER_COLUMNS": [], "FilterValueResolver": object},
        "app.schema_loader": {"load_schema_from_file": lambda path: []},
        "app.vector_store": {"ingest_example_record": lambda **k: "demo"},
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


def _demo_lookup_user(email: str):
    if email.strip().lower().endswith(DEMO_DOMAIN):
        return {"EMAILID": email.strip().lower(), "LOGIN_PAGE": "Executive"}
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="data/demo/chat_history_demo.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo-prices-after", type=float, default=None,
                        help="Seconds after startup to install demo list prices (shows repricing).")
    args = parser.parse_args()

    os.environ.setdefault("CHAT_HISTORY_DB", args.db)
    os.environ.setdefault("JWT_SECRET", "local-demo-secret-change-me")
    os.environ.setdefault("JWT_EXPIRY_MINUTES", "720")
    _install_stubs()

    from app import api

    api.lookup_user = _demo_lookup_user

    if args.demo_prices_after is not None:
        def install_later() -> None:
            time.sleep(args.demo_prices_after)
            from app.analytics.pricing import book as pricing
            from app.analytics.pricing.repricing import reprice_unpriced_steps

            pricing.install_prices(
                {  # DEMO ONLY: approximate published list prices, USD per 1M tokens
                    "gemini-2.5-flash": pricing.ModelPrice(0.30, 0.03, 2.50),
                    "gemini-2.5-pro": pricing.ModelPrice(1.25, 0.125, 10.0, long_input_uncached=2.50,
                                                         long_input_cached=0.25, long_output=15.0),
                },
                source="DEMO price book (stand-in for the Cloud Billing Catalog API)",
            )
            reprice_unpriced_steps(os.environ["CHAT_HISTORY_DB"])

        threading.Thread(target=install_later, daemon=True).start()

    import uvicorn

    uvicorn.run(api.app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
