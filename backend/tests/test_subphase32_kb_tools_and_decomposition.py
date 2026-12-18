"""Sub-Phase 3.2 unit tests: read-only KB tools and 2-3 sub-query decomposition."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.rag.engine import decompose_compound_query
from app.services.rag.retriever import RetrievedChunk
from app.services.tools.registry import (
    HARD_MAX_TOOL_STEPS,
    TOOL_REGISTRY,
    ListTenantDocumentsArgs,
    ReadDocumentSectionArgs,
    ToolPermissionError,
    ToolStepLimitError,
    execute_allowlisted_tool,
)


def _make_tenant(*, allowed_tools: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid4(),
        slug="kb-tools-test",
        bot_config_json={
            "capabilities": {"agentic_tools": True},
            "allowed_tools": allowed_tools,
            "max_tool_steps_per_turn": 3,
        },
        integrations_json_encrypted=None,
    )


def test_kb_tools_registered_read_only_and_forbid_extra_args() -> None:
    assert HARD_MAX_TOOL_STEPS == 3
    assert TOOL_REGISTRY["list_tenant_documents"].requires_approval is False
    assert TOOL_REGISTRY["read_document_section"].requires_approval is False

    assert ListTenantDocumentsArgs(limit=10).limit == 10
    assert ReadDocumentSectionArgs(
        document_title="Employee Handbook",
        section_query="Leave Policy",
        max_chunks=4,
    ).max_chunks == 4

    with pytest.raises(ValidationError):
        ListTenantDocumentsArgs.model_validate({"limit": 5, "smuggled": True})
    with pytest.raises(ValidationError):
        ReadDocumentSectionArgs.model_validate({"document_title": "FAQ", "extra_field": "nope"})


@pytest.mark.asyncio
async def test_list_tenant_documents_executes_and_enforces_rbac_and_step_cap() -> None:
    blocked = _make_tenant(allowed_tools=["search_knowledge_base"])
    allowed = _make_tenant(allowed_tools=["list_tenant_documents"])
    dummy_factory = MagicMock()
    dummy_session = MagicMock()
    settings = Settings()

    async with httpx.AsyncClient() as http_client:
        with pytest.raises(ToolPermissionError):
            await execute_allowlisted_tool(
                tenant=blocked,
                tool_name="list_tenant_documents",
                raw_arguments={"limit": 10},
                step_index=0,
                global_session=dummy_session,
                settings=settings,
                http_client=http_client,
                session_factory=dummy_factory,
            )

        with pytest.raises(ToolStepLimitError):
            await execute_allowlisted_tool(
                tenant=allowed,
                tool_name="list_tenant_documents",
                raw_arguments={"limit": 10},
                step_index=HARD_MAX_TOOL_STEPS,
                global_session=dummy_session,
                settings=settings,
                http_client=http_client,
                session_factory=dummy_factory,
            )

        fake_docs = [
            {
                "document_id": str(uuid4()),
                "title": "Pricing Guide",
                "source_type": "pdf",
                "source_uri": "upload://pricing.pdf",
                "chunk_count": 14,
            }
        ]
        with patch(
            "app.services.tools.registry.list_tenant_documents_summary",
            new=AsyncMock(return_value=fake_docs),
        ):
            outcome = await execute_allowlisted_tool(
                tenant=allowed,
                tool_name="list_tenant_documents",
                raw_arguments={"limit": 10},
                step_index=0,
                global_session=dummy_session,
                settings=settings,
                http_client=http_client,
                session_factory=dummy_factory,
            )

    assert outcome.status == "executed"
    assert outcome.result["document_count"] == 1
    assert outcome.result["documents"][0]["title"] == "Pricing Guide"


@pytest.mark.asyncio
async def test_read_document_section_returns_chunks_for_verification_sheet() -> None:
    tenant = _make_tenant(allowed_tools=["read_document_section"])
    fake_chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Security Policy",
        source_uri="upload://security.md",
        chunk_index=2,
        content="All tenant tables enforce PostgreSQL FORCE ROW LEVEL SECURITY.",
        metadata_json={"heading_path": "Database Isolation"},
        similarity=0.95,
    )

    async with httpx.AsyncClient() as http_client:
        with patch(
            "app.services.tools.registry.read_tenant_document_section",
            new=AsyncMock(return_value=[fake_chunk]),
        ):
            outcome = await execute_allowlisted_tool(
                tenant=tenant,
                tool_name="read_document_section",
                raw_arguments={
                    "document_title": "Security Policy",
                    "section_query": "Database Isolation",
                    "max_chunks": 4,
                },
                step_index=1,
                global_session=MagicMock(),
                settings=Settings(),
                http_client=http_client,
                session_factory=MagicMock(),
            )

    assert outcome.status == "executed"
    assert len(outcome.retrieved_chunks) == 1
    assert outcome.result["chunk_count"] == 1
    assert outcome.result["sections"][0]["heading_path"] == "Database Isolation"


def test_decompose_compound_query_handles_three_parts_and_comparisons() -> None:
    three_parts = decompose_compound_query(
        "What is the refund policy? How fast is shipping? What is the warranty duration?"
    )
    assert len(three_parts) == 3

    comp = decompose_compound_query("Compare Starter plan pricing vs Enterprise SLA limits")
    assert len(comp) == 3
    assert "starter plan pricing" in comp[1].lower()
    assert "enterprise sla limits" in comp[2].lower()
