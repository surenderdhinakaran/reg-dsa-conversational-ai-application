import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

from app.pipeline import run_text2sql


def main() -> None:
    session_id = "local"
    print("Text2SQL backend CLI. Type 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        result = run_text2sql(question, session_id=session_id)
        answer = result.get("answer")
        sql = result.get("sql")
        chart = result.get("chart")
        followups = result.get("followup_questions") or []
        print("\nAnswer:")
        print(answer)
        if sql:
            print("\nSQL:")
            print(sql)
        if chart:
            title = chart.get("title") if isinstance(chart, dict) else None
            if title:
                print("\nChart Title:")
                print(title)
            print("\nChart:")
            print(chart)
        if followups:
            print("\nFollow-up questions:")
            for question in followups:
                print(f"- {question}")


if __name__ == "__main__":
    main()
