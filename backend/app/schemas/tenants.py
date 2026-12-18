"""Pydantic v2 schemas for Tenant CRUD, preset switching, and Kill Switches."""

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.presets import CapabilityFlags, TenantBotConfig


class TenantCreateRequest(BaseModel):
    """Create a tenant from one of the 10 presets plus optional capability overrides."""

    model_config = ConfigDict(extra="forbid")

    slug: str = Field(min_length=2, max_length=120, pattern=r"^[a-z0-9][a-z0-9-]*[a-z0-9]$")
    name: str = Field(min_length=2, max_length=255)
    bot_preset: str = Field(default="01_customer_support", min_length=3, max_length=64)
    capability_overrides: dict[str, bool] | None = None
    allowed_domains: list[str] = Field(default_factory=list)
    branding_json: dict[str, Any] = Field(default_factory=dict)
    business_hours_json: dict[str, Any] | None = None
    excluded_contacts: list[str] = Field(default_factory=list)
    system_prompt_overrides: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    monthly_retainer_cents: int = Field(default=0, ge=0)
    monthly_llm_budget_usd: Decimal = Field(default=Decimal("10.0000"), ge=Decimal("0"))
    is_demo: bool = False
    expires_at: datetime | None = None

    @field_validator("capability_overrides")
    @classmethod
    def validate_capability_keys(cls, value: dict[str, bool] | None) -> dict[str, bool] | None:
        if value is None:
            return None
        valid_keys = set(CapabilityFlags.model_fields.keys())
        unknown = set(value.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown capability flags: {sorted(unknown)}")
        return value


class TenantUpdateRequest(BaseModel):
    """Partial update for a tenant, including live preset switching and capability toggles."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=2, max_length=255)
    bot_preset: str | None = Field(default=None, min_length=3, max_length=64)
    capability_overrides: dict[str, bool] | None = None
    bot_config_json: TenantBotConfig | None = None
    is_active: bool | None = None
    allowed_domains: list[str] | None = None
    branding_json: dict[str, Any] | None = None
    business_hours_json: dict[str, Any] | None = None
    excluded_contacts: list[str] | None = None
    system_prompt_overrides: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    monthly_retainer_cents: int | None = Field(default=None, ge=0)
    monthly_llm_budget_usd: Decimal | None = Field(default=None, ge=Decimal("0"))

    @field_validator("capability_overrides")
    @classmethod
    def validate_capability_keys(cls, value: dict[str, bool] | None) -> dict[str, bool] | None:
        if value is None:
            return None
        valid_keys = set(CapabilityFlags.model_fields.keys())
        unknown = set(value.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown capability flags: {sorted(unknown)}")
        return value


class TenantResponse(BaseModel):
    """Public/operator view of a tenant (excludes encrypted virtual key and integration secrets)."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    slug: str
    name: str
    bot_preset: str
    bot_config_json: dict[str, Any]
    is_demo: bool
    is_active: bool
    expires_at: datetime | None
    allowed_domains: list[str]
    branding_json: dict[str, Any]
    business_hours_json: dict[str, Any] | None
    excluded_contacts: list[str]
    system_prompt_overrides: str | None
    confidence_threshold: float
    monthly_retainer_cents: int
    monthly_llm_budget_usd: Decimal
    created_at: datetime
    updated_at: datetime


class SystemControlResponse(BaseModel):
    """Emergency kill switch state."""

    model_config = ConfigDict(from_attributes=True)

    key: str
    enabled: bool
    updated_by: UUID | None
    updated_at: datetime


class SystemControlUpdateRequest(BaseModel):
    """Toggle a kill switch on or off."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool
