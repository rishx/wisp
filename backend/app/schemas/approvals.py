"""Strict Pydantic v2 schemas for Suppression List, Human Approval Queue, and Workflows 2 & 3."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

SuppressionReason = Literal["unsubscribe", "not_interested", "bounce", "manual"]
Jurisdiction = Literal["IN_DPDP", "EU_GDPR", "US_CANSPAM", "OTHER"]
ApprovalItemType = Literal[
    "outreach_email",
    "demo_link",
    "proposal",
    "bot_deploy",
    "agentic_action",
    "return_request",
]
ApprovalStatus = Literal["pending", "approved", "rejected", "executed", "expired"]
ReplyIntent = Literal[
    "interested",
    "meeting_requested",
    "objection",
    "not_interested",
    "unsubscribe",
    "out_of_office",
    "other",
]


class SuppressionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email_or_phone: str = Field(min_length=3, max_length=320)
    reason: SuppressionReason = "manual"
    jurisdiction: Jurisdiction = "IN_DPDP"


class SuppressionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email_or_phone: str
    reason: SuppressionReason
    jurisdiction: Jurisdiction
    created_at: datetime


class ApprovalItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID | None
    item_type: ApprovalItemType
    status: ApprovalStatus
    payload_json: dict[str, Any]
    reviewed_by: UUID | None
    reviewed_at: datetime | None
    created_at: datetime


class AutoDemoQueueRequest(BaseModel):
    """Workflow 2: Queue a personalized demo link for human approval before outreach."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: UUID
    prospect_contact: str = Field(min_length=3, max_length=320)
    company_name: str = Field(min_length=2, max_length=200)
    demo_url: str = Field(min_length=8, max_length=2048)
    notes: str | None = Field(default=None, max_length=1000)


class OutreachDraftRequest(BaseModel):
    """Workflow 3a: Generate a personalized outreach email or proposal into Approval Queue."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: UUID | None = None
    draft_type: Literal["outreach_email", "proposal"] = "outreach_email"
    prospect_name: str = Field(min_length=2, max_length=120)
    prospect_contact: str = Field(min_length=3, max_length=320)
    company_name: str = Field(min_length=2, max_length=200)
    detected_gaps: list[str] = Field(min_length=1, max_length=6)
    demo_url: str | None = Field(default=None, max_length=2048)
    monthly_retainer_label: str = Field(default="INR 25,000/month", max_length=80)


class ReplyClassifyRequest(BaseModel):
    """Workflow 3b: Classify an inbound prospect reply and auto-suppress opt-outs."""

    model_config = ConfigDict(extra="forbid")

    prospect_contact: str = Field(min_length=3, max_length=320)
    reply_text: str = Field(min_length=1, max_length=4000)
    jurisdiction: Jurisdiction = "IN_DPDP"


class ReplyClassifyResponse(BaseModel):
    intent: ReplyIntent
    auto_suppressed: bool
    recommended_next_action: str
