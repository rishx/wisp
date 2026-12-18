"""Normalized InboundMessage and strict Pydantic v2 LLM output contracts."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.schemas.presets import ChannelType

ConversationStage = Literal["new", "qualifying", "booked", "escalated", "closed"]
ConversationStatus = Literal["bot", "escalated", "closed"]


class InboundMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: UUID
    channel: ChannelType
    external_user_id: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1, max_length=4000)
    source_tag: str | None = Field(default=None, max_length=120)
    conversation_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    deep_read: bool = False


class CapturedLeadData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    email: str | None = None
    phone: str | None = None
    need: str | None = None
    budget: str | None = None
    timeline: str | None = None


class RequestedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMChatOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    needs_human: bool = False
    next_stage: ConversationStage = "qualifying"
    captured_lead: CapturedLeadData | None = None
    requested_tool: RequestedToolCall | None = None


class ChatTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    external_user_id: str = Field(default="operator-test-user", min_length=1, max_length=255)
    channel: ChannelType = "widget"
    source_tag: str | None = None
    conversation_id: UUID | None = None
    deep_read: bool = False


class InternalChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None
    deep_read: bool = False


class EvidenceChunk(BaseModel):
    """Retrieved source chunk attached for click-to-verify citation highlighting."""

    document_title: str
    source_uri: str
    page: int | None = None
    heading_path: str | None = None
    similarity: float
    excerpt: str


class ChatTurnResponse(BaseModel):
    conversation_id: UUID
    answer: str
    citations: list[str]
    confidence_score: float
    stage: ConversationStage
    status: ConversationStatus
    needs_human: bool
    is_after_hours: bool
    budget_fallback: bool = False
    guardrail_triggered: bool = False
    lead_id: UUID | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    agent_steps: list[dict[str, Any]] = Field(default_factory=list)
    groundedness_score: float | None = None
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    latency_ms: int | None = None


class TenantUserCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    role: Literal["employee", "manager"] = "employee"


class TenantUserLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class TenantUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    email: EmailStr
    role: Literal["employee", "manager"]
    is_active: bool
    created_at: datetime
