"""Unit tests for Sub-Phase 2.3: Atomic idempotent approval dispatch across all 5 write tools."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import HTTPException

from app.api.v1.approvals import approve_item, compute_approval_argument_hash
from app.core.config import Settings
from app.db.models.global_models import ApprovalItem
from app.schemas.integrations import TenantIntegrationsUpdateRequest
from app.schemas.presets import TenantBotConfig
from app.services.integrations.tenant_integrations import serialize_encrypted_integrations
from app.services.tools.registry import execute_allowlisted_tool


def _test_settings() -> Settings:
    return Settings(
        jwt_secret_key="unit-test-jwt-secret-key-at-least-32-chars",
        secrets_encryption_key="unit-test-fernet-secret-key-at-least-32-chars",
    )


def _make_request(http_client: httpx.AsyncClient) -> SimpleNamespace:
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(http_client=http_client)))


class _ScalarResult:
    def __init__(self, value: object) -> None:
        self._value = value

    def scalar_one_or_none(self) -> object:
        return self._value


class _FakeApprovalSession:
    """In-memory async session simulating atomic UPDATE ... WHERE status = 'pending'."""

    def __init__(self, *, item: ApprovalItem, tenant: SimpleNamespace) -> None:
        self.item = item
        self.tenant = tenant
        self.commits = 0
        self.rollbacks = 0

    async def execute(self, stmt: object) -> _ScalarResult:
        sql = str(stmt)
        if sql.startswith("UPDATE approval_items"):
            if self.item.status != "pending":
                return _ScalarResult(None)
            params = stmt.compile().params  # type: ignore[attr-defined]
            self.item.status = params["status"]
            self.item.reviewed_by = params["reviewed_by"]
            self.item.reviewed_at = params["reviewed_at"]
            if "payload_json" in params:
                self.item.payload_json = params["payload_json"]
            return _ScalarResult(self.item.id)
        if "FROM approval_items" in sql:
            return _ScalarResult(self.item)
        if "FROM tenants" in sql:
            return _ScalarResult(self.tenant)
        return _ScalarResult(None)

    async def commit(self) -> None:
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1

    async def refresh(self, _obj: object) -> None:
        return None


async def test_execute_allowlisted_tool_stores_argument_hash_on_queued_write() -> None:
    settings = _test_settings()
    cfg = TenantBotConfig(
        capabilities={"rag": True, "agentic_tools": True},
        allowed_tools=["create_crm_deal"],
        max_tool_steps_per_turn=3,
    )
    tenant = SimpleNamespace(
        id=uuid4(),
        slug="acme",
        bot_config_json=cfg.model_dump(mode="json"),
        integrations_encrypted_json=None,
    )

    added: list[ApprovalItem] = []
    session = AsyncMock()
    session.add = lambda obj: added.append(obj)

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
        res = await execute_allowlisted_tool(
            tenant=tenant,
            tool_name="create_crm_deal",
            raw_arguments={
                "contact_name": "Priya Sharma",
                "contact_email": "priya@example.com",
                "deal_value_usd": "4500",
                "notes": "Enterprise rollout",
            },
            step_index=0,
            global_session=session,
            settings=settings,
            http_client=client,
        )

    assert res.status == "queued_for_approval"
    assert len(added) == 1
    queued = added[0]
    expected = compute_approval_argument_hash(
        item_type="agentic_action",
        tool_name="create_crm_deal",
        arguments=queued.payload_json["arguments"],
    )
    assert queued.payload_json["argument_hash"] == expected


@pytest.mark.parametrize(
    ("tool_name", "item_type", "arguments", "expected_hubspot_path"),
    [
        (
            "create_crm_deal",
            "agentic_action",
            {
                "contact_name": "Ananya Rao",
                "contact_email": "ananya@enterprise.io",
                "deal_value_usd": "12000",
                "notes": "Annual contract",
            },
            "/crm/v3/objects/deals",
        ),
        (
            "submit_return_request",
            "return_request",
            {
                "order_number": "ORD-1009",
                "customer_email_or_phone": "ananya@enterprise.io",
                "reason": "Damaged box",
                "item_sku": "SKU-42",
            },
            "/crm/v3/objects/notes",
        ),
        (
            "create_support_ticket",
            "agentic_action",
            {
                "customer_name": "Ananya Rao",
                "customer_contact": "ananya@enterprise.io",
                "subject": "API rate limit",
                "description": "Need higher burst quota.",
                "priority": "high",
            },
            "/crm/v3/objects/notes",
        ),
        (
            "create_booking_request",
            "agentic_action",
            {
                "customer_name": "Ananya Rao",
                "customer_contact": "ananya@enterprise.io",
                "requested_datetime": "2026-12-20 11:00 IST",
                "topic": "Architecture review",
            },
            "/crm/v3/objects/notes",
        ),
    ],
)
async def test_approve_item_dispatches_crm_write_once_and_blocks_double_click(
    tool_name: str,
    item_type: str,
    arguments: dict[str, object],
    expected_hubspot_path: str,
) -> None:
    settings = _test_settings()
    cipher = serialize_encrypted_integrations(
        TenantIntegrationsUpdateRequest(hubspot_private_app_token="pat-approve-test"),
        settings,
    )
    tenant = SimpleNamespace(
        id=uuid4(),
        slug="acme",
        integrations_encrypted_json=cipher,
    )
    arg_hash = compute_approval_argument_hash(
        item_type=item_type,
        tool_name=tool_name,
        arguments=arguments,
    )
    item = ApprovalItem(
        id=uuid4(),
        tenant_id=tenant.id,
        item_type=item_type,
        status="pending",
        payload_json={
            "tool_name": tool_name,
            "tenant_slug": "acme",
            "arguments": arguments,
            "argument_hash": arg_hash,
        },
        created_at=datetime.now(UTC),
    )
    operator = SimpleNamespace(id=uuid4(), role="admin")
    session = _FakeApprovalSession(item=item, tenant=tenant)

    outbound_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        outbound_calls.append(request.url.path)
        return httpx.Response(201, json={"id": "hs-ext-777"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        req = _make_request(client)
        updated = await approve_item(
            item_id=item.id,
            request=req,  # type: ignore[arg-type]
            operator=operator,  # type: ignore[arg-type]
            session=session,  # type: ignore[arg-type]
            settings=settings,
        )
        assert updated.status == "executed"
        assert updated.payload_json["execution_result"]["dispatched"] is True
        assert updated.payload_json["execution_result"]["provider"] == "hubspot"
        assert updated.payload_json["execution_result"]["external_id"] == "hs-ext-777"
        assert outbound_calls == [expected_hubspot_path]

        # Second click / retry must return 409 Conflict and NEVER re-dispatch outbound HTTP
        with pytest.raises(HTTPException) as exc_info:
            await approve_item(
                item_id=item.id,
                request=req,  # type: ignore[arg-type]
                operator=operator,  # type: ignore[arg-type]
                session=session,  # type: ignore[arg-type]
                settings=settings,
            )
        assert exc_info.value.status_code == 409
        assert outbound_calls == [expected_hubspot_path]


async def test_approve_item_dispatches_trigger_client_webhook_and_rejects_tampered_hash() -> None:
    settings = _test_settings()
    cipher = serialize_encrypted_integrations(
        TenantIntegrationsUpdateRequest(client_crm_webhook_url="https://93.184.216.34/events"),
        settings,
    )
    tenant = SimpleNamespace(
        id=uuid4(),
        slug="acme",
        integrations_encrypted_json=cipher,
    )
    arguments = {"event_name": "lead.qualified", "payload": {"score": 92}}
    valid_hash = compute_approval_argument_hash(
        item_type="agentic_action",
        tool_name="trigger_client_webhook",
        arguments=arguments,
    )

    tampered_item = ApprovalItem(
        id=uuid4(),
        tenant_id=tenant.id,
        item_type="agentic_action",
        status="pending",
        payload_json={
            "tool_name": "trigger_client_webhook",
            "arguments": {"event_name": "lead.qualified", "payload": {"score": 9999}},
            "argument_hash": valid_hash,
        },
        created_at=datetime.now(UTC),
    )
    operator = SimpleNamespace(id=uuid4(), role="admin")
    tampered_session = _FakeApprovalSession(item=tampered_item, tenant=tenant)

    webhook_hits = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal webhook_hits
        webhook_hits += 1
        body = json.loads(request.content.decode("utf-8"))
        assert body["event_name"] == "lead.qualified"
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        req = _make_request(client)
        with pytest.raises(HTTPException) as exc_info:
            await approve_item(
                item_id=tampered_item.id,
                request=req,  # type: ignore[arg-type]
                operator=operator,  # type: ignore[arg-type]
                session=tampered_session,  # type: ignore[arg-type]
                settings=settings,
            )
        assert exc_info.value.status_code == 409
        assert webhook_hits == 0

        good_item = ApprovalItem(
            id=uuid4(),
            tenant_id=tenant.id,
            item_type="agentic_action",
            status="pending",
            payload_json={
                "tool_name": "trigger_client_webhook",
                "arguments": arguments,
                "argument_hash": valid_hash,
            },
            created_at=datetime.now(UTC),
        )
        good_session = _FakeApprovalSession(item=good_item, tenant=tenant)
        approved = await approve_item(
            item_id=good_item.id,
            request=req,  # type: ignore[arg-type]
            operator=operator,  # type: ignore[arg-type]
            session=good_session,  # type: ignore[arg-type]
            settings=settings,
        )
        assert approved.status == "executed"
        assert approved.payload_json["execution_result"]["dispatched"] is True
        assert webhook_hits == 1
