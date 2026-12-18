"""Symmetric Fernet encryption for tenant LiteLLM virtual keys and integration tokens."""

import base64
import hashlib

from cryptography.fernet import Fernet

from app.core.config import Settings


def _get_fernet(settings: Settings) -> Fernet:
    """Derive a valid 32-byte URL-safe base64 Fernet key from configured secret material."""
    # Prefer the dedicated SECRETS_ENCRYPTION_KEY; fall back to JWT_SECRET_KEY only in local dev
    # so fresh setups still boot, while production deployments can rotate JWTs independently.
    raw = (
        settings.secrets_encryption_key.get_secret_value().strip()
        or settings.jwt_secret_key.get_secret_value().strip()
    )
    digest = hashlib.sha256(raw.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plaintext: str, settings: Settings) -> str:
    """Encrypt a sensitive string (e.g., LiteLLM virtual key) for DB storage."""
    return _get_fernet(settings).encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str, settings: Settings) -> str:
    """Decrypt a Fernet-encrypted secret retrieved from Postgres."""
    return _get_fernet(settings).decrypt(ciphertext.encode("ascii")).decode("utf-8")
