"""Strict Pydantic v2 schemas for encrypted tenant integrations (CRM, Cal.com, WA, Chatwoot, Store)."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class TenantIntegrationsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hubspot_private_app_token: str | None = Field(default=None, max_length=512)
    client_crm_webhook_url: str | None = Field(default=None, max_length=2048)
    calcom_webhook_secret: str | None = Field(default=None, max_length=256)
    calcom_booking_url: str | None = Field(default=None, max_length=2048)
    whatsapp_verify_token: str | None = Field(default=None, max_length=256)
    whatsapp_app_secret: str | None = Field(default=None, max_length=256)
    whatsapp_phone_number_id: str | None = Field(default=None, max_length=64)
    whatsapp_access_token: str | None = Field(default=None, max_length=512)
    chatwoot_base_url: str | None = Field(default=None, max_length=2048)
    chatwoot_account_id: int | None = Field(default=None, ge=1)
    chatwoot_inbox_id: int | None = Field(default=None, ge=1)
    chatwoot_api_token: str | None = Field(default=None, max_length=512)
    # E-commerce read-only order tracking
    shopify_store_domain: str | None = Field(default=None, max_length=255)
    shopify_access_token: str | None = Field(default=None, max_length=512)
    woocommerce_base_url: str | None = Field(default=None, max_length=2048)
    woocommerce_consumer_key: str | None = Field(default=None, max_length=256)
    woocommerce_consumer_secret: str | None = Field(default=None, max_length=256)


class TenantIntegrationsStatusResponse(BaseModel):
    tenant_id: UUID
    has_hubspot_token: bool
    has_client_crm_webhook: bool
    has_calcom_secret: bool
    calcom_booking_url: str | None = None
    has_whatsapp_config: bool = False
    has_chatwoot_config: bool = False
    has_store_config: bool = False


class CRMSyncResponse(BaseModel):
    lead_id: UUID
    synced: bool
    provider: str
    crm_external_id: str | None = None


class CalcomWebhookAck(BaseModel):
    status: str
    event: str
    lead_id: UUID | None = None
    reminder_scheduled: bool = False


class DueReminderPayload(BaseModel):
    tenant_id: str
    tenant_name: str
    attendee_name: str
    attendee_email: str
    start_time: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)
