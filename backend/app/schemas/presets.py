"""Typed Pydantic v2 schema for the YAML chatbot presets and tenant bot_config_json."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AccessMode = Literal["public_widget", "internal_auth", "channel_webhook"]
ChannelType = Literal["widget", "whatsapp", "internal", "voice", "demo"]
AllowlistedTool = Literal[
    "search_knowledge_base",
    "list_tenant_documents",
    "read_document_section",
    "fetch_public_webpage",
    "lookup_order_status",
    "crm_lookup_contact",
    "submit_return_request",
    "create_crm_deal",
    "generate_quote_draft",
    "trigger_client_webhook",
    "create_support_ticket",
    "create_booking_request",
]


class CapabilityFlags(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rag: bool = True
    lead_capture: bool = False
    appointment_booking: bool = False
    human_escalation: bool = False
    whatsapp_nudge: bool = False
    order_lookup: bool = False
    agentic_tools: bool = False
    voice_adapter: bool = False


class TenantBotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    access_mode: AccessMode = "public_widget"
    channels: list[ChannelType] = Field(default_factory=lambda: ["widget"])
    capabilities: CapabilityFlags = Field(default_factory=CapabilityFlags)
    allowed_tools: list[AllowlistedTool] = Field(default_factory=list)
    max_tool_steps_per_turn: int = Field(default=0, ge=0, le=3)
    multilingual_hinglish: bool = True
    # Configurable per-tenant RAG recall (default 5; raise to 10-20 for huge manuals/patch notes)
    retrieval_top_k: int = Field(default=5, ge=1, le=20)
    hybrid_search: bool = True
    system_instructions: str = ""
    fallback_message: str = (
        "I am connecting you with our team so you get the exact right answer."
    )


class PresetDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset_id: str = Field(min_length=3, max_length=64)
    display_name: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=5, max_length=500)
    default_confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    config: TenantBotConfig
