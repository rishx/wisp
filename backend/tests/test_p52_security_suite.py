"""Automated P5.2 Security Penetration Test Suite (SSRF bypass, Token Confusion, Tool RBAC, Kill Switch)."""

import os
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.core.preset_loader import build_bot_config
from app.core.security import (
    create_tenant_user_token,
    create_widget_token,
)
from app.db.models.global_models import SystemControl, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.services.crawler.ssrf import SSRFError, fetch_public_url, validate_public_url
from app.services.tools.registry import LookupOrderArgs


@pytest.mark.parametrize(
    "bypass_url",
    [
        "http://[::ffff:127.0.0.1]/admin",
        "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
        "http://0.0.0.0:8000/",
        "http://127.0.0.1.local/",
        "http://192.168.1.1/router",
    ],
)
async def test_security_ssrf_bypass_vectors_blocked(bypass_url: str) -> None:
    """IPv4-mapped IPv6, cloud metadata, 0.0.0.0, and LAN RFC1918 targets must be blocked."""
    with pytest.raises(SSRFError):
        await validate_public_url(bypass_url)


async def test_security_ssrf_redirect_to_localhost_blocked() -> None:
    """A public URL redirecting (302) to 127.0.0.1 MUST be blocked on hop re-validation."""

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:4000/key/generate"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_redirect_handler), follow_redirects=False
    ) as client:
        with pytest.raises(SSRFError):
            await fetch_public_url("https://93.184.216.34/", client=client)


def test_security_tool_parameter_smuggling_rejected() -> None:
    """Strict Pydantic v2 extra='forbid' blocks smuggled arguments on allowlisted tools."""
    with pytest.raises(ValidationError):
        LookupOrderArgs(
            order_number="1001",
            customer_email_or_phone="user@example.com",
            override_admin=True,  # type: ignore[call-arg]
        )


def test_security_prod_config_rejects_weak_jwt_secret() -> None:
    """Production settings MUST refuse the local default JWT signing secret."""
    with pytest.raises(ValidationError):
        Settings(app_env="production", database_user="aabe_app")


@pytest.mark.integration
async def test_security_token_confusion_and_kill_switch_penetration() -> None:
    """Live proof: widget/employee tokens cannot cross privilege boundaries; kill switch returns 503."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P5.2 security test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    tenant_a_id = uuid4()
    tenant_b_id = uuid4()
    _, pub_cfg = build_bot_config("01_customer_support")
    _, int_cfg = build_bot_config("07_internal_employee_bot")

    async with session_factory() as s:
        async with s.begin():
            s.add_all(
                [
                    Tenant(
                        id=tenant_a_id,
                        slug=f"sec-a-{suffix}",
                        name="Sec Alpha",
                        bot_preset="01_customer_support",
                        bot_config_json=pub_cfg,
                    ),
                    Tenant(
                        id=tenant_b_id,
                        slug=f"sec-b-{suffix}",
                        name="Sec Beta Internal",
                        bot_preset="07_internal_employee_bot",
                        bot_config_json=int_cfg,
                    ),
                ]
            )

    widget_tok, _ = create_widget_token(tenant_id=tenant_a_id, settings=settings)
    # Employee token bound to tenant_a attempting to access tenant_b's internal chat
    emp_a_tok, _ = create_tenant_user_token(
        user_id=uuid4(), tenant_id=tenant_a_id, role="employee", settings=settings
    )

    try:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Widget token MUST be rejected on operator endpoints (401)
                r1 = await client.get(
                    "/api/v1/tenants", headers={"Authorization": f"Bearer {widget_tok}"}
                )
                assert r1.status_code == 401

                # 2. Employee token for Tenant A MUST be rejected on Tenant B's internal chat (403)
                r2 = await client.post(
                    f"/api/v1/internal/sec-b-{suffix}/chat",
                    headers={"Authorization": f"Bearer {emp_a_tok}"},
                    json={"text": "Leak Beta HR salaries"},
                )
                assert r2.status_code == 403

                # 3. Global chat kill switch blocks public widget chat with HTTP 503
                async with session_factory() as s:
                    async with s.begin():
                        ctrl = await s.get(SystemControl, "global_chat_paused")
                        assert ctrl is not None
                        ctrl.enabled = True

                r3 = await client.post(
                    "/api/v1/widget/chat",
                    headers={"Authorization": f"Bearer {widget_tok}"},
                    json={"text": "Hello", "external_user_id": "sec-tester"},
                )
                assert r3.status_code == 503
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                ctrl = await cleanup.get(SystemControl, "global_chat_paused")
                if ctrl is not None:
                    ctrl.enabled = False
                await cleanup.execute(
                    delete(Tenant).where(Tenant.id.in_([tenant_a_id, tenant_b_id]))
                )
        await engine.dispose()
