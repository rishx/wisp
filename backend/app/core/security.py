"""Argon2id hashing and strictly scoped PyJWT tokens (operator, tenant_user, widget)."""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from app.core.config import Settings

_password_hasher = PasswordHasher()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password with Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Constant-time Argon2id password verification."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except VerifyMismatchError:
        return False


def create_operator_token(
    *,
    operator_id: UUID,
    role: str,
    settings: Settings,
) -> tuple[str, int]:
    """Mint a signed HS256 JWT for an authenticated workspace operator."""
    now = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.jwt_access_token_expire_minutes)
    payload: dict[str, Any] = {
        "sub": str(operator_id),
        "role": role,
        "token_type": "operator",
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return token, int(expires_delta.total_seconds())


def decode_operator_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and strictly validate an operator JWT (rejects tenant_user and widget tokens)."""
    payload: dict[str, Any] = jwt.decode(
        token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=[settings.jwt_algorithm],
        options={"require": ["sub", "role", "token_type", "exp", "iat"]},
    )
    if payload.get("token_type") != "operator":
        raise jwt.InvalidTokenError("Token is not an operator access token.")
    return payload


def create_tenant_user_token(
    *,
    user_id: UUID,
    tenant_id: UUID,
    role: str,
    settings: Settings,
) -> tuple[str, int]:
    """Mint a tenant-scoped JWT for Internal Business Workspace employees."""
    now = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.jwt_access_token_expire_minutes)
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "tenant_id": str(tenant_id),
        "role": role,
        "token_type": "tenant_user",
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return token, int(expires_delta.total_seconds())


def decode_tenant_user_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and validate an employee JWT strictly bound to token_type='tenant_user'."""
    payload: dict[str, Any] = jwt.decode(
        token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=[settings.jwt_algorithm],
        options={"require": ["sub", "tenant_id", "role", "token_type", "exp", "iat"]},
    )
    if payload.get("token_type") != "tenant_user":
        raise jwt.InvalidTokenError("Token is not a tenant_user access token.")
    return payload


def create_widget_token(
    *,
    tenant_id: UUID,
    settings: Settings,
    expire_days: int | None = None,
) -> tuple[str, int]:
    """Mint a public embeddable widget token scoped strictly to ONE tenant_id."""
    now = datetime.now(UTC)
    days = expire_days if expire_days is not None else settings.widget_token_expire_days
    expires_delta = timedelta(days=days)
    payload: dict[str, Any] = {
        "tenant_id": str(tenant_id),
        "token_type": "widget",
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    token = jwt.encode(
        payload,
        settings.jwt_secret_key.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return token, int(expires_delta.total_seconds())


def decode_widget_token(token: str, settings: Settings) -> UUID:
    """Decode and validate a scoped widget token; returns the bound tenant UUID."""
    payload: dict[str, Any] = jwt.decode(
        token,
        settings.jwt_secret_key.get_secret_value(),
        algorithms=[settings.jwt_algorithm],
        options={"require": ["tenant_id", "token_type", "exp", "iat"]},
    )
    if payload.get("token_type") != "widget":
        raise jwt.InvalidTokenError("Token is not a widget token.")
    return UUID(str(payload["tenant_id"]))
