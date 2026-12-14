from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.utils import build_http_url  # noqa: E402

try:
    from dotenv import load_dotenv
except Exception:
    def load_dotenv(*_args, **_kwargs) -> None:
        return None

def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Trigger Redis filter cache refresh.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/chatbot/filters/cache/refresh")
    parser.add_argument("--user-email", default=os.getenv("FILTER_CACHE_REFRESH_USER_EMAIL", ""))
    parser.add_argument("--timeout", type=int, default=900, help="HTTP timeout in seconds.")
    args = parser.parse_args()

    url = args.url
    if args.user_email:
        separator = "&" if urllib.parse.urlparse(url).query else "?"
        url = f"{url}{separator}{urllib.parse.urlencode({'user_email': args.user_email})}"

    print(f"Backend refresh URL: {url}")
    print(f"User email scope: {args.user_email or 'backend default'}")
    print("Calling refresh API. This can take several minutes on the first run...")

    try:
        url = build_http_url(url)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    started = time.perf_counter()
    request = urllib.request.Request(url, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            status = response.status
    except urllib.error.URLError as exc:
        print(f"Refresh failed: {exc}")
        print("Check that the backend is running at http://127.0.0.1:8000")
        raise SystemExit(1)

    elapsed = time.perf_counter() - started
    print(f"Refresh API returned HTTP {status} in {elapsed:.1f}s")
    if body:
        try:
            print(json.dumps(json.loads(body), indent=2))
        except json.JSONDecodeError:
            print(body)


if __name__ == "__main__":
    main()
