"""Unit and integration tests for Batch P5.1: Tool RBAC, Max-3-Step Cap, Bot #8 & Bot #9."""

import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.core.preset_loader import build_bot_config
from app.core.security import create_operator_token, hash_password
from app.db.models.global_models import ApprovalItem, Operator, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.services.tools.registry import (
    ToolPermissionError,
    ToolStepLimitError,
    execute_allowlisted_tool,
)


async def test_tool_rbac_and_max_3_step_cap() -> None:
    """Non-agentic tenant is blocked; agentic tenant cannot exceed 3 steps/turn."""
    _, support_cfg = build_bot_config("01_customer_support")
    _, agentic_cfg = build_bot_config("09_agentic_automation")

    support_tenant = Tenant(id=uuid4(), slug="sup", name="Support", bot_config_json=support_cfg)
    agentic_tenant = Tenant(id=uuid4(), slug="ag", name="Agentic", bot_config_json=agentic_cfg)
    cfg = Settings(app_env="local", database_user="aabe_app")

    async with httpx.AsyncClient() as client:
        with pytest.raises(ToolPermissionError):
            await execute_allowlisted_tool(
                tenant=support_tenant,
                tool_name="generate_quote_draft",
                raw_arguments={
                    "customer_name": "Asha",
                    "plan_name": "Pro",
                    "quantity": 1,
                    "unit_price_usd": "200",
                },
                step_index=0,
                global_session=None,  # type: ignore[arg-type]
                settings=cfg,
                http_client=client,
            )

        # Step index 3 (4th step) MUST raise ToolStepLimitError
        with pytest.raises(ToolStepLimitError):
            await execute_allowlisted_tool(
                tenant=agentic_tenant,
                tool_name="generate_quote_draft",
                raw_arguments={
                    "customer_name": "Asha",
                    "plan_name": "Pro",
                    "quantity": 1,
                    "unit_price_usd": "200",
                },
                step_index=3,
                global_session=None,  # type: ignore[arg-type]
                settings=cfg,
                http_client=client,
            )


@pytest.mark.integration
async def test_bot8_order_return_and_bot9_agentic_approval_queue() -> None:
    """Live proof: Bot #8 queues returns & blocks CRM tools; Bot #9 quotes & queues CRM deals."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P5.1 integration test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    bot8_id = uuid4()
    bot9_id = uuid4()
    _, cfg8 = build_bot_config("09_agentic_automation")
    cfg8["allowed_tools"] = ["lookup_order_status", "submit_return_request"]
    _, cfg9 = build_bot_config("09_agentic_automation")
    created_approvals: list[str] = []

    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=f"tools-admin-{suffix}@aabe-test.com",
                password_hash=hash_password("Str0ngPass-P51!"),
                role="admin",
                is_active=True,
            )
            s.add(op)
            s.add_all(
                [
                    Tenant(
                        id=bot8_id,
                        slug=f"orders-{suffix}",
                        name="D2C Store",
                        bot_preset="09_agentic_automation",
                        bot_config_json=cfg8,
                    ),
                    Tenant(
                        id=bot9_id,
                        slug=f"agentic-{suffix}",
                        name="Agency Pro",
                        bot_preset="09_agentic_automation",
                        bot_config_json=cfg9,
                    ),
                ]
            )
            await s.flush()
            op_id = op.id

    token, _ = create_operator_token(operator_id=op_id, role="admin", settings=settings)
    headers = {"Authorization": f"Bearer {token}"}

    try:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Bot #8 submits return request -> queued in approval_items (return_request)
                ret = await client.post(
                    f"/api/v1/tenants/{bot8_id}/tools/execute",
                    headers=headers,
                    json={
                        "tool_name": "submit_return_request",
                        "arguments": {
                            "order_number": "1042",
                            "customer_email_or_phone": "buyer@example.com",
                            "reason": "Damaged box on arrival",
                        },
                    },
                )
                assert ret.status_code == 200, ret.text
                assert ret.json()["status"] == "queued_for_approval"
                created_approvals.append(ret.json()["approval_item_id"])

                # 2. Bot #8 MUST be blocked (403) from calling create_crm_deal
                denied = await client.post(
                    f"/api/v1/tenants/{bot8_id}/tools/execute",
                    headers=headers,
                    json={
                        "tool_name": "create_crm_deal",
                        "arguments": {
                            "contact_name": "Vikram",
                            "contact_email": "vikram@example.com",
                            "deal_value_usd": "500",
                        },
                    },
                )
                assert denied.status_code == 403

                # 3. Bot #9 executes read-only quote draft with exact Decimal math
                quote = await client.post(
                    f"/api/v1/tenants/{bot9_id}/tools/execute",
                    headers=headers,
                    json={
                        "tool_name": "generate_quote_draft",
                        "arguments": {
                            "customer_name": "Meera",
                            "plan_name": "Retainer Pro",
                            "quantity": 2,
                            "unit_price_usd": "300",
                            "discount_pct": "10",
                        },
                    },
                )
                assert quote.status_code == 200, quote.text
                assert quote.json()["status"] == "executed"
                assert quote.json()["result"]["total_usd"] == "540.00"

                # 4. Bot #9 create_crm_deal routes to Approval Queue (never unapproved write)
                deal = await client.post(
                    f"/api/v1/tenants/{bot9_id}/tools/execute",
                    headers=headers,
                    json={
                        "tool_name": "create_crm_deal",
                        "arguments": {
                            "contact_name": "Meera",
                            "contact_email": "meera@example.com",
                            "deal_value_usd": "540",
                        },
                    },
                )
                assert deal.status_code == 200, deal.text
                assert deal.json()["status"] == "queued_for_approval"
                created_approvals.append(deal.json()["approval_item_id"])
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                if created_approvals:
                    await cleanup.execute(
                        delete(ApprovalItem).where(ApprovalItem.id.in_(created_approvals))
                    )
                await cleanup.execute(delete(Tenant).where(Tenant.id.in_([bot8_id, bot9_id])))
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
        await engine.dispose()
