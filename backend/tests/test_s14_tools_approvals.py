"""Unit tests for Step 1.4: new allowlisted Agentic tools and approval webhook dispatch."""

from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.tools.registry import (
    HARD_MAX_TOOL_STEPS,
    TOOL_REGISTRY,
    CreateBookingRequestArgs,
    CreateSupportTicketArgs,
    SearchKnowledgeBaseArgs,
    ToolPermissionError,
    execute_allowlisted_tool,
)


def test_new_agentic_tools_registered_with_expected_gates() -> None:
    assert HARD_MAX_TOOL_STEPS == 3
    assert TOOL_REGISTRY["search_knowledge_base"].requires_approval is False
    assert TOOL_REGISTRY["fetch_public_webpage"].requires_approval is False
    assert TOOL_REGISTRY["create_support_ticket"].requires_approval is True
    assert TOOL_REGISTRY["create_booking_request"].requires_approval is True


def test_new_tool_args_enforce_strict_pydantic_contracts() -> None:
    kb = SearchKnowledgeBaseArgs(query="refund policy", top_k=4, source_type="pdf")
    assert kb.top_k == 4

    ticket = CreateSupportTicketArgs(
        customer_name="Alex Doe",
        customer_contact="alex@example.com",
        subject="Billing question",
        description="Need invoice copy for April.",
        priority="high",
    )
    assert ticket.priority == "high"

    booking = CreateBookingRequestArgs(
        customer_name="Alex Doe",
        customer_contact="alex@example.com",
        requested_datetime="2026-12-15 15:00 IST",
        topic="Product walkthrough",
    )
    assert booking.topic == "Product walkthrough"

    with pytest.raises(ValidationError):
        SearchKnowledgeBaseArgs.model_validate({"query": "refund", "extra_arg": "blocked"})


@pytest.mark.asyncio
async def test_fetch_public_webpage_blocks_ssrf_targets() -> None:
    fake_tenant = SimpleNamespace(
        id=uuid4(),
        slug="demo",
        bot_config_json={
            "capabilities": {"agentic_tools": True},
            "allowed_tools": ["fetch_public_webpage"],
            "max_tool_steps_per_turn": 3,
        },
        integrations_encrypted_json=None,
    )
    settings = Settings(app_env="local", database_user="aabe_app")
    async with httpx.AsyncClient() as client:
        with pytest.raises(ToolPermissionError, match="SSRF"):
            await execute_allowlisted_tool(
                tenant=fake_tenant,  # type: ignore[arg-type]
                tool_name="fetch_public_webpage",
                raw_arguments={"url": "http://127.0.0.1:8000/secret"},
                step_index=0,
                global_session=None,  # type: ignore[arg-type]
                settings=settings,
                http_client=client,
            )
