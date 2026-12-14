from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict
from urllib import parse


JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_http_url(base_url: str, endpoint: str = "") -> str:
    """Join a configured base URL with an internal endpoint path, safely.

    Only http(s) URLs with a host are accepted, the endpoint must be a plain
    absolute path, and the joined URL must still point at the same scheme and
    host:port as the base. This keeps outbound requests pinned to the
    configured service (SSRF hardening) even if an endpoint value is malformed.
    """
    base_url = (base_url or "").strip()
    base = parse.urlsplit(base_url)
    if base.scheme not in ("http", "https") or not base.hostname:
        raise ValueError(f"Refusing to request a non-HTTP(S) or host-less URL: {base_url!r}")
    if endpoint and (not endpoint.startswith("/") or endpoint.startswith("//") or "\\" in endpoint):
        raise ValueError(f"Endpoint must be an absolute path starting with '/': {endpoint!r}")
    url = base_url.rstrip("/") + endpoint
    joined = parse.urlsplit(url)
    if joined.scheme != base.scheme or joined.netloc != base.netloc:
        raise ValueError(f"Refusing URL that does not match the configured host: {url!r}")
    return url


def resolve_path_within(root: Path | str, user_path: Path | str) -> Path:
    """Resolve a caller-supplied path and require it to stay inside ``root``.

    Relative paths resolve against the current directory as usual; the result
    (after following ``..`` and symlinks) must be ``root`` or below it.
    """
    root_resolved = Path(root).resolve()
    resolved = Path(user_path).expanduser().resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(f"Path must be inside {root_resolved}: {resolved}")
    return resolved


def extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = JSON_RE.search(text)
        if not match:
            raise
        return json.loads(match.group(0))
