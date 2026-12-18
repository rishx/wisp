"""Static allowlisted Pydantic tool registry with per-tenant RBAC, 3-step cap & Approval Queue."""

import hashlib
import json
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models.global_models import ApprovalItem, Tenant
from app.schemas.presets import TenantBotConfig
from app.services.crawler.ssrf import SSRFError, fetch_public_url
from app.services.crm import CRMAdapterError, build_crm_adapter
from app.services.ingestion.parsers import parse_html_to_markdown
from app.services.integrations.tenant_integrations import load_encrypted_integrations
from app.services.rag.embeddings import EmbeddingProvider
from app.services.rag.retriever import (
    RetrievedChunk,
    list_tenant_documents_summary,
    read_tenant_document_section,
    search_tenant_chunks,
)
from app.services.tools.ecommerce import lookup_store_order

HARD_MAX_TOOL_STEPS = 3


class ToolPermissionError(PermissionError):
    """Raised when a tenant tries to invoke a tool outside its allowlist or capabilities."""


class ToolStepLimitError(RuntimeError):
    """Raised when a turn exceeds the strict max-3-tool-steps cap."""


# --- Strict Pydantic v2 argument contracts (extra="forbid" prevents parameter smuggling) ---
class LookupOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_number: str = Field(min_length=1, max_length=64)
    customer_email_or_phone: str = Field(min_length=3, max_length=320)


class CrmLookupContactArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    email_or_phone_or_name: str = Field(min_length=2, max_length=320)


class SubmitReturnArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_number: str = Field(min_length=1, max_length=64)
    customer_email_or_phone: str = Field(min_length=3, max_length=320)
    reason: str = Field(min_length=3, max_length=500)
    item_sku: str | None = Field(default=None, max_length=100)


class CreateCrmDealArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contact_name: str = Field(min_length=2, max_length=120)
    contact_email: str = Field(min_length=5, max_length=320)
    deal_value_usd: Decimal = Field(gt=Decimal("0"))
    notes: str = Field(default="", max_length=1000)


class GenerateQuoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_name: str = Field(min_length=2, max_length=120)
    plan_name: str = Field(min_length=2, max_length=120)
    quantity: int = Field(default=1, ge=1, le=1000)
    unit_price_usd: Decimal = Field(gt=Decimal("0"))
    discount_pct: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), le=Decimal("50"))


class TriggerWebhookArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_name: str = Field(min_length=2, max_length=80)
    payload: dict[str, Any] = Field(default_factory=dict)


class SearchKnowledgeBaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=5, ge=1, le=10)
    source_type: Literal["pdf", "docx", "txt", "url"] | None = None


class ListTenantDocumentsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(default=20, ge=1, le=50)


class ReadDocumentSectionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_title: str = Field(min_length=1, max_length=200)
    section_query: str | None = Field(default=None, max_length=200)
    max_chunks: int = Field(default=6, ge=1, le=10)


class FetchPublicWebpageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=8, max_length=2048)


class CreateSupportTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_name: str = Field(min_length=2, max_length=120)
    customer_contact: str = Field(min_length=3, max_length=320)
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=5, max_length=2000)
    priority: Literal["low", "normal", "high"] = "normal"


class CreateBookingRequestArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_name: str = Field(min_length=2, max_length=120)
    customer_contact: str = Field(min_length=3, max_length=320)
    requested_datetime: str = Field(min_length=4, max_length=120)
    topic: str = Field(min_length=3, max_length=300)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    requires_approval: bool
    approval_item_type: Literal["agentic_action", "return_request"] = "agentic_action"


# Static Python allowlist — no dynamic eval or arbitrary agent plugins
TOOL_REGISTRY: dict[str, ToolSpec] = {
    "search_knowledge_base": ToolSpec(
        name="search_knowledge_base",
        description="Re-query the tenant knowledge base with refined keywords or source_type.",
        args_model=SearchKnowledgeBaseArgs,
        requires_approval=False,
    ),
    "list_tenant_documents": ToolSpec(
        name="list_tenant_documents",
        description="List indexed document titles, source types, and chunk counts in this workspace.",
        args_model=ListTenantDocumentsArgs,
        requires_approval=False,
    ),
    "read_document_section": ToolSpec(
        name="read_document_section",
        description=(
            "Read ordered chunks from a specific indexed document, optionally filtered by "
            "heading or section keyword."
        ),
        args_model=ReadDocumentSectionArgs,
        requires_approval=False,
    ),
    "fetch_public_webpage": ToolSpec(
        name="fetch_public_webpage",
        description="Read-only SSRF-hardened fetch of a public webpage into Markdown excerpt.",
        args_model=FetchPublicWebpageArgs,
        requires_approval=False,
    ),
    "lookup_order_status": ToolSpec(
        name="lookup_order_status",
        description="Read-only Shopify/WooCommerce order tracking with checkout verification.",
        args_model=LookupOrderArgs,
        requires_approval=False,
    ),
    "crm_lookup_contact": ToolSpec(
        name="crm_lookup_contact",
        description=(
            "Read-only CRM lookup by customer email, phone, or name returning minimal "
            "contact details and open deals."
        ),
        args_model=CrmLookupContactArgs,
        requires_approval=False,
    ),
    "submit_return_request": ToolSpec(
        name="submit_return_request",
        description="Policy-gated return/refund intake routed to Human Approval Queue.",
        args_model=SubmitReturnArgs,
        requires_approval=True,
        approval_item_type="return_request",
    ),
    "create_crm_deal": ToolSpec(
        name="create_crm_deal",
        description="Queue a new CRM deal creation for human approval.",
        args_model=CreateCrmDealArgs,
        requires_approval=True,
        approval_item_type="agentic_action",
    ),
    "generate_quote_draft": ToolSpec(
        name="generate_quote_draft",
        description="Deterministic Decimal quote calculation draft (read-only).",
        args_model=GenerateQuoteArgs,
        requires_approval=False,
    ),
    "trigger_client_webhook": ToolSpec(
        name="trigger_client_webhook",
        description="Queue an outbound client webhook trigger for human approval.",
        args_model=TriggerWebhookArgs,
        requires_approval=True,
        approval_item_type="agentic_action",
    ),
    "create_support_ticket": ToolSpec(
        name="create_support_ticket",
        description="Queue a customer support ticket for human review and dispatch.",
        args_model=CreateSupportTicketArgs,
        requires_approval=True,
        approval_item_type="agentic_action",
    ),
    "create_booking_request": ToolSpec(
        name="create_booking_request",
        description="Queue an appointment or demo booking request for human confirmation.",
        args_model=CreateBookingRequestArgs,
        requires_approval=True,
        approval_item_type="agentic_action",
    ),
}


@dataclass(frozen=True)
class ToolExecutionResult:
    tool_name: str
    status: Literal["executed", "queued_for_approval"]
    result: dict[str, Any]
    approval_item_id: UUID | None = None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)


def _hash_approval_payload(
    *,
    item_type: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    canonical = json.dumps(
        {
            "item_type": item_type,
            "tool_name": tool_name,
            "arguments": arguments,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def execute_allowlisted_tool(
    *,
    tenant: Tenant,
    tool_name: str,
    raw_arguments: dict[str, Any],
    step_index: int,
    global_session: AsyncSession,
    settings: Settings,
    http_client: httpx.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbeddingProvider | None = None,
) -> ToolExecutionResult:
    """Validate RBAC, step cap, and Pydantic args; execute read-only or queue write for approval."""
    bot_config = TenantBotConfig.model_validate(tenant.bot_config_json)
    if not bot_config.capabilities.agentic_tools:
        raise ToolPermissionError("Agentic tool execution is disabled for this tenant.")

    effective_max_steps = min(bot_config.max_tool_steps_per_turn, HARD_MAX_TOOL_STEPS)
    if step_index >= effective_max_steps:
        raise ToolStepLimitError(
            f"Tool step limit reached (max {effective_max_steps} steps per turn)."
        )

    if tool_name not in TOOL_REGISTRY or tool_name not in bot_config.allowed_tools:
        raise ToolPermissionError(
            f"Tool '{tool_name}' is not allowlisted for tenant '{tenant.slug}'."
        )

    spec = TOOL_REGISTRY[tool_name]
    validated = spec.args_model.model_validate(raw_arguments)

    # Mandatory Human Approval Queue gate for all write / financial / outbound actions
    if spec.requires_approval:
        serialized_args = validated.model_dump(mode="json")
        arg_hash = _hash_approval_payload(
            item_type=spec.approval_item_type,
            tool_name=tool_name,
            arguments=serialized_args,
        )
        approval = ApprovalItem(
            tenant_id=tenant.id,
            item_type=spec.approval_item_type,
            status="pending",
            payload_json={
                "tool_name": tool_name,
                "tenant_slug": tenant.slug,
                "arguments": serialized_args,
                "argument_hash": arg_hash,
            },
        )
        global_session.add(approval)
        await global_session.commit()
        await global_session.refresh(approval)
        return ToolExecutionResult(
            tool_name=tool_name,
            status="queued_for_approval",
            approval_item_id=approval.id,
            result={
                "message": (
                    f"Action '{tool_name}' has been queued for human approval "
                    f"(reference: {approval.id})."
                )
            },
        )

    # Safe deterministic read-only tools
    if isinstance(validated, SearchKnowledgeBaseArgs):
        if session_factory is None or embedder is None:
            raise ToolPermissionError("Knowledge base search tool requires active RAG context.")
        query_vec = (await embedder.embed_texts([validated.query]))[0]
        found = await search_tenant_chunks(
            session_factory,
            tenant_id=tenant.id,
            query_embedding=query_vec,
            query_text=validated.query,
            top_k=validated.top_k,
            use_hybrid=bot_config.hybrid_search,
            source_type=validated.source_type,
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="executed",
            retrieved_chunks=found,
            result={
                "query": validated.query,
                "match_count": len(found),
                "matches": [
                    {
                        "document_title": c.document_title,
                        "source_uri": c.source_uri,
                        "heading_path": c.metadata_json.get("heading_path"),
                        "similarity": round(c.similarity, 4),
                        "excerpt": c.content[:600],
                    }
                    for c in found
                ],
            },
        )

    if isinstance(validated, ListTenantDocumentsArgs):
        if session_factory is None:
            raise ToolPermissionError("Document listing tool requires active database context.")
        docs = await list_tenant_documents_summary(
            session_factory,
            tenant_id=tenant.id,
            limit=validated.limit,
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="executed",
            result={"document_count": len(docs), "documents": docs},
        )

    if isinstance(validated, ReadDocumentSectionArgs):
        if session_factory is None:
            raise ToolPermissionError("Document section tool requires active database context.")
        section_chunks = await read_tenant_document_section(
            session_factory,
            tenant_id=tenant.id,
            document_title=validated.document_title,
            section_query=validated.section_query,
            max_chunks=validated.max_chunks,
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="executed",
            retrieved_chunks=section_chunks,
            result={
                "document_title": validated.document_title,
                "section_query": validated.section_query,
                "chunk_count": len(section_chunks),
                "sections": [
                    {
                        "document_title": c.document_title,
                        "chunk_index": c.chunk_index,
                        "heading_path": c.metadata_json.get("heading_path"),
                        "excerpt": c.content[:800],
                    }
                    for c in section_chunks
                ],
            },
        )

    if isinstance(validated, FetchPublicWebpageArgs):
        try:
            page = await fetch_public_url(
                validated.url,
                max_bytes=min(settings.max_url_fetch_bytes, 2 * 1024 * 1024),
                timeout_seconds=min(settings.url_fetch_timeout_seconds, 8.0),
            )
        except SSRFError as exc:
            raise ToolPermissionError(f"Blocked by SSRF policy: {exc}") from exc
        title, sections = parse_html_to_markdown(page.body, page.content_type)
        excerpt = sections[0].text[:8000] if sections else ""
        web_chunks = (
            [
                RetrievedChunk(
                    chunk_id=uuid4(),
                    document_id=uuid4(),
                    document_title=title or page.final_url,
                    source_uri=page.final_url,
                    chunk_index=0,
                    content=excerpt,
                    metadata_json={"heading_path": "Live Web Fetch"},
                    similarity=1.0,
                )
            ]
            if excerpt
            else []
        )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="executed",
            result={
                "url": page.final_url,
                "title": title,
                "excerpt": excerpt,
            },
            retrieved_chunks=web_chunks,
        )

    if isinstance(validated, LookupOrderArgs):
        integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)
        order_info = await lookup_store_order(
            integrations=integrations,
            http_client=http_client,
            order_number=validated.order_number,
            customer_email_or_phone=validated.customer_email_or_phone,
        )
        return ToolExecutionResult(tool_name=tool_name, status="executed", result=order_info)

    if isinstance(validated, CrmLookupContactArgs):
        adapter = build_crm_adapter(
            tenant=tenant,
            settings=settings,
            http_client=http_client,
        )
        if adapter is None:
            return ToolExecutionResult(
                tool_name=tool_name,
                status="executed",
                result={
                    "found": False,
                    "configured": False,
                    "message": "No CRM integration is configured for this workspace.",
                },
            )
        try:
            contact = await adapter.lookup_contact(validated.email_or_phone_or_name)
        except CRMAdapterError as exc:
            return ToolExecutionResult(
                tool_name=tool_name,
                status="executed",
                result={
                    "found": False,
                    "configured": True,
                    "provider": adapter.provider_name,
                    "error": str(exc),
                },
            )
        if contact is None:
            return ToolExecutionResult(
                tool_name=tool_name,
                status="executed",
                result={
                    "found": False,
                    "configured": True,
                    "provider": adapter.provider_name,
                    "query": validated.email_or_phone_or_name,
                },
            )
        return ToolExecutionResult(
            tool_name=tool_name,
            status="executed",
            result={
                "found": True,
                "configured": True,
                "provider": contact.provider,
                "contact": {
                    "id": contact.id,
                    "name": contact.name,
                    "email": contact.email,
                    "phone": contact.phone,
                    "company": contact.company,
                    "open_deals": [
                        deal.model_dump(exclude_none=True) for deal in contact.open_deals
                    ],
                },
            },
        )

    if isinstance(validated, GenerateQuoteArgs):
        subtotal = validated.unit_price_usd * Decimal(validated.quantity)
        discount = subtotal * (validated.discount_pct / Decimal("100"))
        total = (subtotal - discount).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return ToolExecutionResult(
            tool_name=tool_name,
            status="executed",
            result={
                "customer_name": validated.customer_name,
                "plan_name": validated.plan_name,
                "quantity": validated.quantity,
                "subtotal_usd": str(subtotal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                "discount_pct": str(validated.discount_pct),
                "total_usd": str(total),
            },
        )

    raise ToolPermissionError(f"No executor wired for tool '{tool_name}'.")
