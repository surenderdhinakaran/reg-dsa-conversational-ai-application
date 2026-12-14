"""Verify Azure AD (Microsoft Entra ID) ID tokens posted to /auth/login.

The dashboard signs users in with MSAL in the browser. Without this check the
chatbot would issue a token for any email that is merely *posted* to it. With
AZURE_AD_TENANT_ID and AZURE_AD_CLIENT_ID set, the posted ``id_token`` must be a
token Microsoft signed for this app and tenant, and its user must match the
email being logged in.

Signing keys are fetched from Microsoft's JWKS endpoint and cached by PyJWT's
``PyJWKClient`` (refetched when an unknown key id appears).
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import jwt

logger = logging.getLogger(__name__)

_EMAIL_CLAIMS = ("preferred_username", "email", "upn", "unique_name")
_clients: dict[str, jwt.PyJWKClient] = {}
_clients_lock = threading.Lock()


class AzureTokenError(ValueError):
    """The ID token is missing, invalid, or for a different user."""


def _jwks_client(tenant_id: str) -> jwt.PyJWKClient:
    with _clients_lock:
        client = _clients.get(tenant_id)
        if client is None:
            url = f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys"
            client = jwt.PyJWKClient(url, cache_keys=True, lifespan=6 * 3600, timeout=10)
            _clients[tenant_id] = client
        return client


def token_email(claims: dict[str, Any]) -> str | None:
    for name in _EMAIL_CLAIMS:
        value = claims.get(name)
        if isinstance(value, str) and "@" in value:
            return value.strip().lower()
    return None


def verify_id_token(
    id_token: str,
    *,
    tenant_id: str,
    client_id: str,
    expected_email: str,
    jwks_client: Any = None,
) -> dict[str, Any]:
    """Return the token's claims, or raise AzureTokenError."""
    if not id_token:
        raise AzureTokenError("Azure AD id_token is required")
    try:
        client = jwks_client or _jwks_client(tenant_id)
        signing_key = client.get_signing_key_from_jwt(id_token)
        claims = jwt.decode(
            id_token,
            signing_key.key,
            algorithms=["RS256"],
            audience=client_id,
            issuer=f"https://login.microsoftonline.com/{tenant_id}/v2.0",
            options={"require": ["exp", "iat", "aud", "iss"]},
            leeway=60,
        )
    except jwt.PyJWTError as exc:
        raise AzureTokenError(f"Azure AD id_token rejected: {exc}") from exc
    email = token_email(claims)
    if not email or email != (expected_email or "").strip().lower():
        raise AzureTokenError("Azure AD id_token belongs to a different user")
    return claims
