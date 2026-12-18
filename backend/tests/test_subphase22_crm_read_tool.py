"""Unit tests for Sub-Phase 2.2: Read-only crm_lookup_contact tool & prompt catalog."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.schemas.integrations import TenantIntegrationsUpdateRequest
from app.schemas.presets import TenantBotConfig
from app.services.integrations.tenant_integrations import serialize_encrypted_integrations
from app.services.rag.prompt_builder import _format_tool_catalog
from app.services.tools.registry import (
    TOOL_REGISTRY,
    ToolPermissionError,
    execute_allowlisted_tool,
)


def _test_settings() -> Settings:
    return Settings(
        jwt_secret_key="unit-test-jwt-secret-key-at-least-32-chars",
        secrets_encryption_key="unit-test-fernet-secret-key-at-least-32-chars",
    )


def _make_tenant(
    *,
    allowed_tools: list[str],
    integrations_cipher: str | None = None,
    agentic_tools: bool = True,
) -> SimpleNamespace:
    cfg = TenantBotConfig(
        capabilities={"rag": True, "agentic_tools": agentic_tools},
        allowed_tools=allowed_tools,
        max_tool_steps_per_turn=3,
    )
    return SimpleNamespace(
        id=uuid4(),
        slug="acme-workspace",
        bot_config_json=cfg.model_dump(mode="json"),
        integrations_encrypted_json=integrations_cipher,
    )


def test_crm_lookup_contact_registered_as_read_only_in_catalog() -> None:
    spec = TOOL_REGISTRY["crm_lookup_contact"]
    assert spec.requires_approval is False

    catalog = _format_tool_catalog(["crm_lookup_contact"])
    assert "crm_lookup_contact" in catalog
    assert "email_or_phone_or_name" in catalog


async def test_crm_lookup_contact_enforces_rbac_and_strict_schema() -> None:
    settings = _test_settings()
    session = AsyncMock()

    blocked_tenant = _make_tenant(allowed_tools=["search_knowledge_base"])
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
        with pytest.raises(ToolPermissionError):
            await execute_allowlisted_tool(
                tenant=blocked_tenant,
                tool_name="crm_lookup_contact",
                raw_arguments={"email_or_phone_or_name": "priya@example.com"},
                step_index=0,
                global_session=session,
                settings=settings,
                http_client=client,
            )

        allowed_tenant = _make_tenant(allowed_tools=["crm_lookup_contact"])
        with pytest.raises(ValidationError):
            await execute_allowlisted_tool(
                tenant=allowed_tenant,
                tool_name="crm_lookup_contact",
                raw_arguments={
                    "email_or_phone_or_name": "priya@example.com",
                    "unexpected_param": "injected",
                },
                step_index=0,
                global_session=session,
                settings=settings,
                http_client=client,
            )
    session.add.assert_not_called()


async def test_crm_lookup_contact_returns_unconfigured_when_no_crm_set() -> None:
    settings = _test_settings()
    session = AsyncMock()
    tenant = _make_tenant(allowed_tools=["crm_lookup_contact"], integrations_cipher=None)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
        outcome = await execute_allowlisted_tool(
            tenant=tenant,
            tool_name="crm_lookup_contact",
            raw_arguments={"email_or_phone_or_name": "priya@example.com"},
            step_index=0,
            global_session=session,
            settings=settings,
            http_client=client,
        )

    assert outcome.status == "executed"
    assert outcome.approval_item_id is None
    assert outcome.result["configured"] is False
    assert outcome.result["found"] is False
    session.add.assert_not_called()


async def test_crm_lookup_contact_fetches_hubspot_contact_and_open_deals() -> None:
    settings = _test_settings()
    session = AsyncMock()
    cipher = serialize_encrypted_integrations(
        TenantIntegrationsUpdateRequest(hubspot_private_app_token="pat-live-mock"),
        settings,
    )
    tenant = _make_tenant(allowed_tools=["crm_lookup_contact"], integrations_cipher=cipher)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/crm/v3/objects/contacts/search":
            body = json.loads(request.content.decode("utf-8"))
            assert body["filterGroups"][0]["filters"][0]["value"] == "vip@enterprise.io"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "404",
                            "properties": {
                                "email": "vip@enterprise.io",
                                "firstname": "Ananya",
                                "lastname": "Rao",
                                "phone": "+919900112233",
                                "company": "Enterprise Corp",
                            },
                        }
                    ]
                },
            )
        if request.url.path == "/crm/v3/objects/contacts/404/associations/deals":
            return httpx.Response(200, json={"results": [{"id": "801"}]})
        if request.url.path == "/crm/v3/objects/deals/batch/read":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "801",
                            "properties": {
                                "dealname": "Enterprise SLA Tier",
                                "dealstage": "contractsent",
                                "amount": "24000",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        outcome = await execute_allowlisted_tool(
            tenant=tenant,
            tool_name="crm_lookup_contact",
            raw_arguments={"email_or_phone_or_name": "vip@enterprise.io"},
            step_index=0,
            global_session=session,
            settings=settings,
            http_client=client,
        )

    assert outcome.status == "executed"
    assert outcome.approval_item_id is None
    assert outcome.result["found"] is True
    assert outcome.result["provider"] == "hubspot"
    assert outcome.result["contact"]["name"] == "Ananya Rao"
    assert outcome.result["contact"]["company"] == "Enterprise Corp"
    assert outcome.result["contact"]["open_deals"] == [
        {
            "id": "801",
            "name": "Enterprise SLA Tier",
            "stage": "contractsent",
            "amount": "24000",
        }
    ]
    session.add.assert_not_called()
