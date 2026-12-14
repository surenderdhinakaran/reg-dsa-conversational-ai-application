"""Where analytics gets a user's display name, department and work country.

No source exists yet: the login access table (T_EMPACCESS_DASHBOARD) has only
EMAILID, LOGIN_PAGE, TAB_NAME, REPORT_NAME, BLH_REPORT and PAM. Until one is
agreed, ``lookup`` returns empty attributes and those analytics fields stay
NULL (the dashboard shows "-").

To plug a source in, call ``register_provider`` once at startup with a function
``email -> UserAttributes | None`` (for example a Snowflake HR view). Results
are cached per email for an hour, and a failing provider never affects chat.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_CACHE_SECONDS = 3600
_CACHE_MAX = 5000


@dataclass(frozen=True)
class UserAttributes:
    name: str | None = None
    department: str | None = None
    work_country: str | None = None


EMPTY = UserAttributes()
Provider = Callable[[str], "UserAttributes | None"]

_provider: Provider | None = None
_cache: dict[str, tuple[float, UserAttributes]] = {}
_lock = threading.Lock()


def register_provider(provider: Provider | None) -> None:
    global _provider
    with _lock:
        _provider = provider
        _cache.clear()


def lookup(email: str | None) -> UserAttributes:
    key = (email or "").strip().lower()
    if not key:
        return EMPTY
    with _lock:
        provider = _provider
        hit = _cache.get(key)
    if provider is None:
        return EMPTY
    now = time.monotonic()
    if hit and now - hit[0] < _CACHE_SECONDS:
        return hit[1]
    try:
        attrs = provider(key) or EMPTY
    except Exception:
        logger.warning("User directory lookup failed for analytics; fields left empty", exc_info=True)
        attrs = EMPTY
    with _lock:
        if len(_cache) >= _CACHE_MAX:
            _cache.clear()
        _cache[key] = (now, attrs)
    return attrs
