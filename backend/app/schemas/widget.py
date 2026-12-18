"""Pydantic v2 schemas for embeddable Shadow DOM widget token, config, and chat."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class WidgetTokenResponse(BaseModel):
    """Scoped widget token + ready-to-paste HTML embed snippet."""

    tenant_id: UUID
    widget_token: str
    expires_in_seconds: int
    embed_snippet: str


class WidgetPublicConfigResponse(BaseModel):
    """Safe public configuration consumed by widget.iife.js on page load."""

    tenant_id: UUID
    name: str
    bot_preset: str
    branding_json: dict[str, Any]
    appointment_booking_enabled: bool


class WidgetChatRequest(BaseModel):
    """Public visitor chat turn payload from the embedded Shadow DOM widget."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2000)
    external_user_id: str = Field(min_length=1, max_length=128)
    conversation_id: UUID | None = None
    source_tag: str | None = Field(default=None, max_length=120)
