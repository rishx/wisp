"""Typed application settings loaded from environment variables / root .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, SecretStr, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ROOT_ENV_FILE = _REPO_ROOT / ".env"
_DEFAULT_PRESETS_DIR = _REPO_ROOT / "presets"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ROOT_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["local", "staging", "production"] = "local"
    app_name: str = "Wisp"
    app_version: str = "1.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    healthcheck_timeout_seconds: float = Field(default=2.5, gt=0.1, le=15.0)
    presets_dir: Path = Field(default=_DEFAULT_PRESETS_DIR)
    public_api_base_url: str = "http://127.0.0.1:8000"

    # Comma-separated CORS allowlist; "*" is permitted for local dev & public widgets
    # (widget endpoints additionally enforce each tenant's allowed_domains list).
    cors_allow_origins: str = "*"

    # JWT signing secret (must be overridden with >=32 random chars outside local dev)
    jwt_secret_key: SecretStr = Field(
        default=SecretStr("local-dev-only-change-before-staging-or-production-32chars")
    )
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=480, ge=5, le=1440)
    widget_token_expire_days: int = Field(default=30, ge=1, le=365)
    # Separate secret for Fernet encryption of stored tenant integration credentials
    secrets_encryption_key: SecretStr = Field(default=SecretStr(""))

    razorpay_webhook_secret: SecretStr = Field(default=SecretStr(""))
    stripe_webhook_secret: SecretStr = Field(default=SecretStr(""))

    # Fixed-window Valkey rate limits for public widget and operator login endpoints
    widget_rate_limit_requests: int = Field(default=20, ge=1, le=1000)
    widget_rate_limit_window_seconds: int = Field(default=60, ge=5, le=3600)
    login_rate_limit_requests: int = Field(default=20, ge=1, le=200)
    login_rate_limit_window_seconds: int = Field(default=60, ge=5, le=3600)

    database_host: str = "127.0.0.1"
    database_port: int = Field(default=5432, ge=1, le=65535)
    database_name: str = "aabe"
    database_user: str = "aabe_app"
    database_password: SecretStr = Field(default=SecretStr("CHANGE_ME_AABE_APP_PW"))
    database_pool_size: int = Field(default=10, ge=1, le=100)
    database_max_overflow: int = Field(default=20, ge=0, le=100)
    migration_database_url: SecretStr = Field(default=SecretStr(""))

    valkey_host: str = "127.0.0.1"
    valkey_port: int = Field(default=6379, ge=1, le=65535)
    valkey_password: SecretStr = Field(default=SecretStr(""))
    valkey_db: int = Field(default=0, ge=0, le=15)

    litellm_base_url: str = "http://127.0.0.1:4000"
    litellm_master_key: SecretStr = Field(default=SecretStr(""))
    chat_model: str = "aabe-chat-default"
    chat_timeout_seconds: float = Field(default=60.0, gt=1.0, le=120.0)
    embedding_model: str = "aabe-embed-local"
    embedding_dimensions: int = 768
    embedding_timeout_seconds: float = Field(default=45.0, gt=1.0, le=120.0)
    # 15 chunks/batch prevents free-tier 30k TPM 429 throttling on large documents
    embedding_batch_size: int = Field(default=15, ge=1, le=200)

    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = Field(default=SecretStr(""))
    telegram_bot_token: SecretStr = Field(default=SecretStr(""))
    telegram_chat_id: str = ""

    # Raised defaults (25 MB docs / 5 MB HTML pages) for large manuals & patch notes
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    max_url_fetch_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)
    url_fetch_timeout_seconds: float = Field(default=15.0, gt=1.0, le=60.0)

    @field_validator("database_user")
    @classmethod
    def reject_superuser_in_runtime(cls, value: str) -> str:
        # Security invariant: FastAPI must never connect as a superuser or table owner,
        # otherwise PostgreSQL FORCE ROW LEVEL SECURITY can be bypassed.
        if value.strip().lower() in {"postgres", "aabe_owner"}:
            raise ValueError(
                "DATABASE_USER must be the non-superuser NOBYPASSRLS role (e.g., 'aabe_app'), "
                "never 'postgres' or 'aabe_owner'."
            )
        return value

    @model_validator(mode="after")
    def enforce_strong_jwt_secret_in_prod(self) -> "Settings":
        # Refuse startup outside local dev if the placeholder JWT secret is still set.
        secret = self.jwt_secret_key.get_secret_value()
        if self.app_env != "local" and (len(secret) < 32 or "local-dev-only" in secret):
            raise ValueError(
                "JWT_SECRET_KEY must be a unique >=32-character secret in staging/production."
            )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origins_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]
        return origins or ["*"]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def postgres_asyncpg_dsn(self) -> str:
        pw = quote_plus(self.database_password.get_secret_value())
        user = quote_plus(self.database_user)
        return (
            f"postgresql://{user}:{pw}"
            f"@{self.database_host}:{self.database_port}/{self.database_name}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sqlalchemy_database_url(self) -> str:
        pw = quote_plus(self.database_password.get_secret_value())
        user = quote_plus(self.database_user)
        return (
            f"postgresql+asyncpg://{user}:{pw}"
            f"@{self.database_host}:{self.database_port}/{self.database_name}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def valkey_url(self) -> str:
        pw = self.valkey_password.get_secret_value()
        if pw:
            encoded_pw = quote_plus(pw)
            return f"redis://:{encoded_pw}@{self.valkey_host}:{self.valkey_port}/{self.valkey_db}"
        return f"redis://{self.valkey_host}:{self.valkey_port}/{self.valkey_db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
