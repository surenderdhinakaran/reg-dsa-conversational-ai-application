"""Employee name, department and work country for analytics, read from Snowflake.

The source is ``EMPLOYEE_DIRECTORY_TABLE`` (default ``T_EMPACCESS_DASHBOARD_ACCESS``,
the access table behind the client's user-metrics page). It is looked up by the
asking employee's email at the start of each question (cached an hour per email
by ``user_directory``). A failing or missing table never affects chat: the fields
are just left empty.

``backfill`` fills the same fields into questions stored before the lookup worked.
It runs once at startup in one worker, and again whenever the app restarts, so
rows stored while the table was unreachable are filled in later.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sqlite3
import threading
from collections.abc import Callable

from . import user_directory
from .user_directory import UserAttributes

logger = logging.getLogger(__name__)

Fetch = Callable[[str], "dict | None"]

_MISSING = "(department IS NULL OR department = '' OR work_country IS NULL OR work_country = '' OR user_name IS NULL OR user_name = '')"


def make_provider(fetch: Fetch) -> user_directory.Provider:
    def provider(email: str) -> UserAttributes | None:
        row = fetch(email)
        if not row:
            return None
        return UserAttributes(name=row.get("name"), department=row.get("department"), work_country=row.get("work_country"))

    return provider


def backfill(db_path: str, lookup: Callable[[str], UserAttributes] = user_directory.lookup) -> int:
    """Fill empty name/department/country on stored questions. Returns rows updated."""
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        emails = [
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT user_email FROM chatbot_turn_analytics WHERE user_email IS NOT NULL AND user_email != '' AND {_MISSING}"
            )
        ]
        updated = 0
        for email in emails:
            attrs = lookup(email)
            if not (attrs.name or attrs.department or attrs.work_country):
                continue
            with conn:
                cur = conn.execute(
                    f"""UPDATE chatbot_turn_analytics
                        SET user_name = COALESCE(NULLIF(user_name, ''), :name),
                            department = COALESCE(NULLIF(department, ''), :department),
                            work_country = COALESCE(NULLIF(work_country, ''), :country)
                        WHERE user_email = :email AND {_MISSING}""",
                    {"name": attrs.name, "department": attrs.department, "country": attrs.work_country, "email": email},
                )
                updated += cur.rowcount
        return updated
    finally:
        conn.close()


def _backfill_once(db_path: str) -> None:
    # One worker does it; the others skip. The lock is released when the worker exits.
    lock_path = os.path.join(os.path.dirname(os.path.abspath(db_path)), ".employee_backfill.lock")
    try:
        handle = open(lock_path, "w")  # noqa: SIM115 - held for the thread's lifetime
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return
    try:
        n = backfill(db_path)
        logger.info("Employee directory backfill: %s stored questions updated", n)
    except Exception:
        logger.warning("Employee directory backfill failed; will retry on next start", exc_info=True)
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def start_default(settings) -> None:
    """Connect the Snowflake employee table and backfill stored questions in the background."""
    table = (settings.employee_directory_table or "").strip()
    if not table:
        logger.info("Employee directory: EMPLOYEE_DIRECTORY_TABLE empty; department/country not recorded")
        return
    from ..snowflake_client import SnowflakeClient

    client = SnowflakeClient(settings)  # own connection: never waits behind chat queries
    user_directory.register_provider(make_provider(lambda email: client.find_employee_attributes(email, table)))
    logger.info("Employee directory: name/department/country from Snowflake %s", table)
    threading.Thread(target=_backfill_once, args=(settings.chat_history_db,), name="employee-backfill", daemon=True).start()
