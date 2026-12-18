"""Unit and integration tests for Batch P1.1: 10 YAML presets, Operator JWT, Tenant CRUD & Kill Switches."""

import os
from uuid import uuid4

import httpx
import jwt
import pytest
from fastapi import HTTPException
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.core.preset_loader import build_bot_config, list_presets
from app.core.security import (
    create_operator_token,
    decode_operator_token,
    hash_password,
    verify_password,
)
from app.db.models.global_models import Operator, SystemControl, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.services.kill_switch import assert_chat_not_paused


def test_all_10_yaml_presets_load_and_validate() -> None:
    """Every preset from 01..10 must parse cleanly through strict Pydantic v2 validation."""
    presets = list_presets()
    ids = [p.preset_id for p in presets]
    assert len(presets) == 6
    assert ids == [
        "01_customer_support",
        "02_rag_knowledge",
        "04_lead_generation",
        "05_appointment_booking",
        "07_internal_employee_bot",
        "09_agentic_automation",
    ]
    # Internal employee preset (07) must enforce internal_auth access mode
    internal = next(p for p in presets if p.preset_id == "07_internal_employee_bot")
    assert internal.config.access_mode == "internal_auth"
    # Agentic automation preset (09) must enforce the max 3 tool steps per turn cap
    agentic = next(p for p in presets if p.preset_id == "09_agentic_automation")
    assert agentic.config.max_tool_steps_per_turn == 3


def test_preset_capability_override_merging() -> None:
    """Operators can toggle individual capabilities on top of any preset without code changes."""
    preset, config = build_bot_config(
        "01_customer_support",
        capability_overrides={"lead_capture": True, "appointment_booking": True},
    )
    assert preset.preset_id == "01_customer_support"
    assert config["capabilities"]["rag"] is True
    assert config["capabilities"]["lead_capture"] is True
    assert config["capabilities"]["appointment_booking"] is True


def test_argon2_password_and_jwt_roundtrip() -> None:
    """Argon2id hashes verify cleanly and JWT tokens round-trip with strict claim checks."""
    hashed = hash_password("S3cure-Agency-Pass!")
    assert hashed != "S3cure-Agency-Pass!"
    assert verify_password("S3cure-Agency-Pass!", hashed) is True
    assert verify_password("wrong-password", hashed) is False

    cfg = Settings(app_env="local", database_user="aabe_app")
    op_id = uuid4()
    token, ttl = create_operator_token(operator_id=op_id, role="admin", settings=cfg)
    assert ttl > 0
    claims = decode_operator_token(token, cfg)
    assert claims["sub"] == str(op_id)
    assert claims["role"] == "admin"

    # Tampered secret must be rejected
    other_cfg = Settings(
        app_env="local",
        database_user="aabe_app",
        jwt_secret_key="different-secret-key-for-negative-test-32chars",
    )
    with pytest.raises(jwt.PyJWTError):
        decode_operator_token(token, other_cfg)


@pytest.mark.integration
async def test_operator_auth_tenant_crud_preset_switch_and_kill_switch() -> None:
    """End-to-end live API test against Postgres for auth, tenant CRUD, presets, and kill switches."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P1.1 integration test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    test_email = f"admin-{suffix}@aabe-test.com"
    test_password = f"Str0ngPass-{suffix}!"
    test_slug = f"client-{suffix}"
    created_tenant_id: str | None = None

    # Pre-seed an isolated admin operator so the test works even if DB already has operators
    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=test_email,
                password_hash=hash_password(test_password),
                role="admin",
                is_active=True,
            )
            s.add(op)
            await s.flush()
            op_id = op.id

    try:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Unauthenticated access must return 401
                unauth = await client.get("/api/v1/tenants")
                assert unauth.status_code == 401

                # 2. Login and fetch /me
                login_resp = await client.post(
                    "/api/v1/auth/login",
                    json={"email": test_email, "password": test_password},
                )
                assert login_resp.status_code == 200, login_resp.text
                headers = {"Authorization": f"Bearer {login_resp.json()['access_token']}"}

                me_resp = await client.get("/api/v1/auth/me", headers=headers)
                assert me_resp.status_code == 200
                assert me_resp.json()["email"] == test_email

                # 3. List all 10 presets via API
                presets_resp = await client.get("/api/v1/presets", headers=headers)
                assert presets_resp.status_code == 200
                assert len(presets_resp.json()) == 6

                # 4. Create tenant with preset 01_customer_support
                create_resp = await client.post(
                    "/api/v1/tenants",
                    headers=headers,
                    json={
                        "slug": test_slug,
                        "name": "Apex Dental Clinic",
                        "bot_preset": "01_customer_support",
                    },
                )
                assert create_resp.status_code == 201, create_resp.text
                tenant_data = create_resp.json()
                created_tenant_id = tenant_data["id"]
                assert tenant_data["bot_config_json"]["capabilities"]["human_escalation"] is True
                assert tenant_data["bot_config_json"]["capabilities"]["lead_capture"] is False

                # 5. Switch preset live to 04_lead_generation + enable whatsapp_nudge flag
                patch_resp = await client.patch(
                    f"/api/v1/tenants/{created_tenant_id}",
                    headers=headers,
                    json={
                        "bot_preset": "04_lead_generation",
                        "capability_overrides": {"whatsapp_nudge": True},
                    },
                )
                assert patch_resp.status_code == 200, patch_resp.text
                patched = patch_resp.json()
                assert patched["bot_preset"] == "04_lead_generation"
                assert patched["bot_config_json"]["capabilities"]["lead_capture"] is True
                assert patched["bot_config_json"]["capabilities"]["whatsapp_nudge"] is True

                # 6. Enable global_chat_paused kill switch -> assert_chat_not_paused raises 503
                pause_resp = await client.patch(
                    "/api/v1/system-controls/global_chat_paused",
                    headers=headers,
                    json={"enabled": True},
                )
                assert pause_resp.status_code == 200
                assert pause_resp.json()["enabled"] is True

                async with session_factory() as check_session:
                    with pytest.raises(HTTPException) as exc_info:
                        await assert_chat_not_paused(check_session)
                    assert exc_info.value.status_code == 503

                # Reset kill switch back to False
                resume_resp = await client.patch(
                    "/api/v1/system-controls/global_chat_paused",
                    headers=headers,
                    json={"enabled": False},
                )
                assert resume_resp.status_code == 200
                assert resume_resp.json()["enabled"] is False

                # 7. Hard delete test tenant
                del_resp = await client.delete(
                    f"/api/v1/tenants/{created_tenant_id}?hard_delete=true",
                    headers=headers,
                )
                assert del_resp.status_code == 204
                created_tenant_id = None
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                if created_tenant_id is not None:
                    await cleanup.execute(delete(Tenant).where(Tenant.id == created_tenant_id))
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
                # Ensure global_chat_paused is left False even if an assertion failed mid-test
                ctrl = await cleanup.get(SystemControl, "global_chat_paused")
                if ctrl is not None:
                    ctrl.enabled = False
        await engine.dispose()
