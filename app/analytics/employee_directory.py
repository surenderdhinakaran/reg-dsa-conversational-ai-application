"""Employee name, department and work country for analytics, read from Snowflake.

The source is ``EMPLOYEE_DIRECTORY_TABLE`` (default ``T_EMPACCESS_DASHBOARD_ACCESS``,
the access table behind the client's user-metrics page). It is looked up by the
asking employee's email at the start of each question (cached an hour per email
by ``user_directory``). A failing or missing table never affects chat: the fields
are just left empty. Only questions asked from now on are filled; stored ones are
not changed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from . import user_directory
from .user_directory import UserAttributes

logger = logging.getLogger(__name__)

Fetch = Callable[[str], "dict | None"]


def make_provider(fetch: Fetch) -> user_directory.Provider:
    def provider(email: str) -> UserAttributes | None:
        row = fetch(email)
        if not row:
            return None
        return UserAttributes(name=row.get("name"), department=row.get("department"), work_country=row.get("work_country"))

    return provider


def start_default(settings) -> None:
    """Read employee name/department/country from the Snowflake table for each new question."""
    table = (settings.employee_directory_table or "").strip()
    if not table:
        logger.info("Employee directory: EMPLOYEE_DIRECTORY_TABLE empty; department/country not recorded")
        return
    from ..snowflake_client import SnowflakeClient

    client = SnowflakeClient(settings)  # own connection: never waits behind chat queries
    user_directory.register_provider(make_provider(lambda email: client.find_employee_attributes(email, table)))
    logger.info("Employee directory: name/department/country from Snowflake %s", table)
