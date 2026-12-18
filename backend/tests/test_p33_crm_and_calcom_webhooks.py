"""Unit and integration tests for Batch P3.3: Signed Cal.com Webhooks & Valkey Reminders."""

import hashlib
import hmac
import json
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete

from app.core.config import get_settings
from app.core.security import create_operator_token, hash_password
from app.db.models.global_models import Operator, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.services.integrations.tenant_integrations import verify_hmac_sha256_signature
from app.workers.reminders import process_due_reminders


def test_hmac_sha256_webhook_signature_verification() -> None:
    """Constant-time HMAC verifier accepts valid signatures and rejects tampered payloads."""
    body = b'{"triggerEvent":"BOOKING_CREATED"}'
    secret = "calcom-test-secret-123"
    sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

    assert verify_hmac_sha256_signature(raw_body=body, secret=secret, received_signature=sig)
    assert verify_hmac_sha256_signature(
        raw_body=body, secret=secret, received_signature=f"sha256={sig}"
    )
    assert not verify_hmac_sha256_signature(
        raw_body=body + b"tampered", secret=secret, received_signature=sig
    )
    assert not verify_hmac_sha256_signature(
        raw_body=body, secret="wrong-secret", received_signature=sig
    )


@pytest.mark.integration
async def test_signed_calcom_webhook_creates_booked_lead_and_valkey_reminder() -> None:
    """Live proof: bad sig -> 401; valid HMAC -> Lead booked under RLS + Valkey reminder queued."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P3.3 integration test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    tenant_id = uuid4()
    slug = f"calcom-{suffix}"
    cal_secret = f"whsec-{suffix}"

    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=f"cal-admin-{suffix}@aabe-test.com",
                password_hash=hash_password("Str0ngPass-P33!"),
                role="admin",
                is_active=True,
            )
            s.add(op)
            s.add(Tenant(id=tenant_id, slug=slug, name="CalCom Clinic"))
            await s.flush()
            op_id = op.id

    token, _ = create_operator_token(operator_id=op_id, role="admin", settings=settings)
    headers = {"Authorization": f"Bearer {token}"}

    try:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Save encrypted Cal.com secret for tenant
                upd = await client.put(
                    f"/api/v1/tenants/{tenant_id}/integrations",
                    headers=headers,
                    json={"calcom_webhook_secret": cal_secret},
                )
                assert upd.status_code == 200, upd.text
                assert upd.json()["has_calcom_secret"] is True

                # 2. Unsigned / bad signature webhook MUST fail with 401
                start_time = (datetime.now(UTC) + timedelta(minutes=30)).isoformat()
                payload_bytes = json.dumps(
                    {
                        "triggerEvent": "BOOKING_CREATED",
                        "payload": {
                            "startTime": start_time,
                            "attendees": [{"name": "Ananya Joshi", "email": "ananya@example.com"}],
                        },
                    }
                ).encode("utf-8")

                bad = await client.post(
                    f"/api/v1/webhooks/calcom/{slug}",
                    content=payload_bytes,
                    headers={"Content-Type": "application/json", "X-Cal-Signature-256": "bad"},
                )
                assert bad.status_code == 401

                # 3. Valid HMAC-signed webhook books lead & enqueues Valkey reminder
                good_sig = hmac.new(cal_secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
                good = await client.post(
                    f"/api/v1/webhooks/calcom/{slug}",
                    content=payload_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "X-Cal-Signature-256": good_sig,
                    },
                )
                assert good.status_code == 200, good.text
                body = good.json()
                assert body["lead_id"] is not None
                assert body["reminder_scheduled"] is True

                # 4. Reminder due immediately (since start_time is 30m out and lead time is 60m)
                processed = await process_due_reminders(
                    valkey=app.state.valkey,
                    settings=settings,
                    http_client=app.state.http_client,
                )
                assert processed >= 1
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(delete(Tenant).where(Tenant.id == tenant_id))
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
        await engine.dispose()
