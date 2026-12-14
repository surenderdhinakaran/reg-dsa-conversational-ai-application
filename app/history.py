from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class SQLHistoryItem:
    question: str
    answer: Optional[str]
    sql: Optional[str]
    rows_sample: Optional[list[dict]]
    summary: Optional[str]
    columns: Optional[list[str]]
    forecast_context: Optional[dict[str, Any]]
    created_at: datetime


class SQLHistoryStore:
    def __init__(self, max_turns: int = 5, max_rows: int = 20) -> None:
        self._data: Dict[str, List[SQLHistoryItem]] = {}
        self._max_turns = max_turns
        self._max_rows = max_rows

    def append(
        self,
        session_id: str,
        question: str,
        answer: Optional[str] = None,
        sql: Optional[str] = None,
        rows_sample: Optional[list[dict]] = None,
        summary: Optional[str] = None,
        columns: Optional[list[str]] = None,
        forecast_context: Optional[dict[str, Any]] = None,
    ) -> None:
        items = self._data.setdefault(session_id, [])
        if rows_sample:
            rows_sample = rows_sample[: self._max_rows]
        items.append(
            SQLHistoryItem(
                question=question,
                answer=answer,
                sql=sql,
                rows_sample=rows_sample,
                summary=summary,
                columns=columns,
                forecast_context=forecast_context,
                created_at=datetime.now(timezone.utc),
            )
        )
        if len(items) > self._max_turns:
            self._data[session_id] = items[-self._max_turns :]

    def latest_sql(self, session_id: str) -> str | None:
        items = self._data.get(session_id, [])
        for item in reversed(items):
            if item.sql:
                return item.sql
        return None

    def latest(self, session_id: str) -> SQLHistoryItem | None:
        items = self._data.get(session_id, [])
        return items[-1] if items else None

    def history(self, session_id: str) -> List[SQLHistoryItem]:
        return list(self._data.get(session_id, []))
