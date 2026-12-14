"""Print a chatbot JWT for local demos, signed with this machine's JWT_SECRET.

Use only against a local demo API. Real logins go through /auth/login.

    JWT_SECRET=... python scripts/demo_token.py --email demo.user@example.com
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.auth import create_access_token  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", required=True)
    args = parser.parse_args()
    print(create_access_token(args.email, extra_claims={"access": {}}))


if __name__ == "__main__":
    main()
