from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
import os

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings, settings
from .snowflake_client import SnowflakeClient


_bearer = HTTPBearer(auto_error=False)
_auth_client: SnowflakeClient | None = None


def get_auth_snowflake_client() -> SnowflakeClient:
    global _auth_client
    if _auth_client is None:
        _auth_client = SnowflakeClient(settings)
    return _auth_client


def lookup_user(email: str, cfg: Settings | None = None) -> Optional[Dict[str, Any]]:
    cfg = cfg or settings
    client = get_auth_snowflake_client()
    return client.find_user_by_email(email, cfg.user_access_table)


def create_access_token(email: str, extra_claims: Dict[str, Any] | None = None, cfg: Settings | None = None) -> str:
    cfg = cfg or settings
    if not cfg.jwt_secret:
        raise RuntimeError("JWT_SECRET is not configured")
    now = datetime.now(timezone.utc)
    test_mode = os.getenv("JWT_TEST_MODE", "false").lower() == "true"
    if test_mode:
        expiry_time = now + timedelta(seconds=5)
    else:
        expiry_time = now + timedelta(minutes=cfg.jwt_expiry_minutes)
    payload: Dict[str, Any] = {
        "sub": email,
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int(expiry_time.timestamp()),
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, cfg.jwt_secret, algorithm=cfg.jwt_algorithm)


def decode_access_token(token: str, cfg: Settings | None = None) -> Dict[str, Any]:
    cfg = cfg or settings
    if not cfg.jwt_secret:
        raise RuntimeError("JWT_SECRET is not configured")
    try:
        return jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def decode_access_token_allow_expired(token: str, cfg: Settings | None = None) -> Dict[str, Any]:
    cfg = cfg or settings
    if not cfg.jwt_secret:
        raise RuntimeError("JWT_SECRET is not configured")
    try:
        return jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm])
    except jwt.ExpiredSignatureError:
        return jwt.decode(token, cfg.jwt_secret, algorithms=[cfg.jwt_algorithm], options={"verify_exp": False})
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Dict[str, Any]:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = decode_access_token(credentials.credentials)
    email = claims.get("email") or claims.get("sub")
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing subject",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return claims


def get_current_user_for_refresh(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> Dict[str, Any]:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = decode_access_token_allow_expired(credentials.credentials)
    email = claims.get("email") or claims.get("sub")
    if not email:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing subject",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return claims
