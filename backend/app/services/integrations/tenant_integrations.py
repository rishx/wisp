"""Fernet-encrypted storage and HMAC verification helpers for per-tenant integrations."""

import hashlib
import hmac
import json

from app.core.config import Settings
from app.core.crypto import decrypt_secret, encrypt_secret
from app.schemas.integrations import TenantIntegrationsUpdateRequest


def serialize_encrypted_integrations(
    payload: TenantIntegrationsUpdateRequest,
    settings: Settings,
) -> str:
    """Encrypt tenant integration tokens/secrets as a single Fernet ciphertext."""
    raw_json = json.dumps(payload.model_dump(exclude_none=True))
    return encrypt_secret(raw_json, settings)


def load_encrypted_integrations(
    ciphertext: str | None,
    settings: Settings,
) -> TenantIntegrationsUpdateRequest:
    """Decrypt and validate per-tenant integration settings (empty model if unset)."""
    if not ciphertext:
        return TenantIntegrationsUpdateRequest()
    raw_json = decrypt_secret(ciphertext, settings)
    return TenantIntegrationsUpdateRequest.model_validate_json(raw_json)


def verify_hmac_sha256_signature(
    *,
    raw_body: bytes,
    secret: str,
    received_signature: str | None,
) -> bool:
    """Constant-time HMAC-SHA256 verification (supports raw hex or 'sha256=<hex>' format)."""
    if not secret or not received_signature:
        return False
    cleaned = received_signature.strip()
    if cleaned.lower().startswith("sha256="):
        cleaned = cleaned[7:]
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, cleaned.lower())
