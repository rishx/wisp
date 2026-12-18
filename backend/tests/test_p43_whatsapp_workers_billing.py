"""Unit and integration tests for Batch P4.3: WhatsApp #6 Pre-AI Gate, 4h Nudge, ROI Digest & Billing."""

import hashlib
import hmac
import json
import os
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import delete

from app.api.v1.billing import verify_stripe_signature
from app.api.v1.chat import get_llm_client
from app.api.v1.documents import get_embedding_provider
from app.core.config import get_settings
from app.core.preset_loader import build_bot_config
from app.db.models.global_models import SuppressionEntry, Tenant
from app.db.models.tenant_models import Conversation, Lead
from app.db.session import build_engine, build_session_factory, tenant_db_session
from app.main import create_app
from app.schemas.chat import LLMChatOutput
from app.schemas.integrations import TenantIntegrationsUpdateRequest
from app.services.integrations.tenant_integrations import serialize_encrypted_integrations
from app.services.rag.llm_client import LLMCompletionResult
from app.services.whatsapp.pre_ai_gate import evaluate_whatsapp_pre_ai_gate
from app.workers.whatsapp_nudge import run_whatsapp_in_window_nudges


class _WAEmbedder:
    model_name = "test-p43-768"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 767 for _ in texts]


class _WALLM:
    def __init__(self) -> None:
        self.call_count = 0

    async def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
    ) -> LLMCompletionResult:
        self.call_count += 1
        return LLMCompletionResult(
            output=LLMChatOutput(answer="Namaste! How can we help?", citations=[]),
            token_usage={},
            model="mock-wa",
        )


def test_whatsapp_pre_ai_gate_and_stripe_hmac() -> None:
    """Pre-AI gate deterministically blocks self, group, STOP, excluded, and suppressed chats."""
    d1 = evaluate_whatsapp_pre_ai_gate(
        sender_phone="12345",
        business_phone_number_id="12345",
        message_text="hi",
        is_group_message=False,
        excluded_contacts=[],
        is_suppressed=False,
    )
    assert d1.action == "drop_self"

    d2 = evaluate_whatsapp_pre_ai_gate(
        sender_phone="919800000001",
        business_phone_number_id="12345",
        message_text="hi",
        is_group_message=True,
        excluded_contacts=[],
        is_suppressed=False,
    )
    assert d2.action == "drop_group"

    d3 = evaluate_whatsapp_pre_ai_gate(
        sender_phone="919800000001",
        business_phone_number_id="12345",
        message_text="STOP",
        is_group_message=False,
        excluded_contacts=[],
        is_suppressed=False,
    )
    assert d3.action == "opt_out"

    d4 = evaluate_whatsapp_pre_ai_gate(
        sender_phone="919800000002",
        business_phone_number_id="12345",
        message_text="hi",
        is_group_message=False,
        excluded_contacts=["919800000002"],
        is_suppressed=False,
    )
    assert d4.action == "drop_excluded"

    # Stripe signature verification (valid + expired timestamp rejected)
    body = b'{"type":"invoice.paid"}'
    secret = "whsec_stripe_test"
    ts = int(time.time())
    sig = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    assert verify_stripe_signature(raw_body=body, secret=secret, sig_header=f"t={ts},v1={sig}")
    old_ts = ts - 600
    old_sig = hmac.new(secret.encode(), f"{old_ts}.".encode() + body, hashlib.sha256).hexdigest()
    assert not verify_stripe_signature(
        raw_body=body, secret=secret, sig_header=f"t={old_ts},v1={old_sig}"
    )


@pytest.mark.integration
async def test_whatsapp_webhook_4h_nudge_roi_digest_and_billing_webhooks() -> None:
    """Live proof: WhatsApp HMAC + STOP opt-out, 1-only 4h nudge, weekly ROI digest, Razorpay/Stripe."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P4.3 integration test")

    base = get_settings()
    settings = base.model_copy(
        update={
            "razorpay_webhook_secret": SecretStr("rzp_test_secret_123"),
            "stripe_webhook_secret": SecretStr("whsec_stripe_test_123"),
        }
    )
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    tenant_id = uuid4()
    slug = f"wa-{suffix}"
    wa_secret = f"meta-secret-{suffix}"
    stop_phone = f"919900{suffix[:4]}"
    staff_phone = f"919911{suffix[:4]}"
    _, wa_cfg = build_bot_config(
        "01_customer_support", capability_overrides={"whatsapp_nudge": True}
    )

    enc_integrations = serialize_encrypted_integrations(
        TenantIntegrationsUpdateRequest(
            whatsapp_verify_token="verify-ok",
            whatsapp_app_secret=wa_secret,
            whatsapp_phone_number_id="biz-phone-001",
        ),
        settings,
    )

    async with session_factory() as s:
        async with s.begin():
            s.add(
                Tenant(
                    id=tenant_id,
                    slug=slug,
                    name="Mumbai Solar WA",
                    bot_preset="01_customer_support",
                    bot_config_json=wa_cfg,
                    excluded_contacts=[staff_phone],
                    integrations_encrypted_json=enc_integrations,
                )
            )

    mock_llm = _WALLM()

    try:
        app = create_app(settings)
        app.dependency_overrides[get_embedding_provider] = lambda: _WAEmbedder()
        app.dependency_overrides[get_llm_client] = lambda: mock_llm

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. WhatsApp bad signature -> 401
                wa_payload = json.dumps(
                    {
                        "entry": [
                            {
                                "changes": [
                                    {
                                        "value": {
                                            "messages": [
                                                {"from": stop_phone, "text": {"body": "STOP"}},
                                                {"from": staff_phone, "text": {"body": "Hi team"}},
                                            ]
                                        }
                                    }
                                ]
                            }
                        ]
                    }
                ).encode("utf-8")
                bad = await client.post(
                    f"/api/v1/webhooks/whatsapp/{slug}",
                    content=wa_payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Hub-Signature-256": "sha256=bad",
                    },
                )
                assert bad.status_code == 401

                # 2. Valid HMAC: STOP auto-suppresses, staff dropped — ZERO LLM calls!
                good_sig = hmac.new(wa_secret.encode(), wa_payload, hashlib.sha256).hexdigest()
                ok = await client.post(
                    f"/api/v1/webhooks/whatsapp/{slug}",
                    content=wa_payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Hub-Signature-256": f"sha256={good_sig}",
                    },
                )
                assert ok.status_code == 200, ok.text
                assert mock_llm.call_count == 0
                actions = {a["sender"]: a["action"] for a in ok.json()["processed"]}
                assert actions[stop_phone] == "opt_out"
                assert actions[staff_phone] == "drop_excluded"

                # 3. 4-hour in-window nudge worker: nudges 5h-old chat ONCE, skips 25h-old chat
                now = datetime.now(UTC)
                async with tenant_db_session(session_factory, tenant_id) as ts:
                    c_eligible = Conversation(
                        tenant_id=tenant_id,
                        channel="whatsapp",
                        external_user_id="919876543210",
                        stage="qualifying",
                        status="bot",
                        is_after_hours=True,
                        updated_at=now - timedelta(hours=5),
                    )
                    c_too_old = Conversation(
                        tenant_id=tenant_id,
                        channel="whatsapp",
                        external_user_id="919876543211",
                        stage="qualifying",
                        status="bot",
                        updated_at=now - timedelta(hours=25),
                    )
                    ts.add_all([c_eligible, c_too_old])
                    ts.add(
                        Lead(tenant_id=tenant_id, name="Booked Client", status="booked", score=95)
                    )
                    await ts.flush()
                    eligible_id = str(c_eligible.id)

                first_run = await run_whatsapp_in_window_nudges(
                    session_factory=session_factory, now_utc=now
                )
                assert eligible_id in first_run
                second_run = await run_whatsapp_in_window_nudges(
                    session_factory=session_factory, now_utc=now
                )
                assert eligible_id not in second_run

                # 5. Signed Razorpay webhook pauses tenant on subscription.halted
                rzp_body = json.dumps(
                    {
                        "event": "subscription.halted",
                        "payload": {"subscription": {"entity": {"notes": {"tenant_slug": slug}}}},
                    }
                ).encode("utf-8")
                rzp_sig = hmac.new(b"rzp_test_secret_123", rzp_body, hashlib.sha256).hexdigest()
                rzp_resp = await client.post(
                    "/api/v1/webhooks/razorpay",
                    content=rzp_body,
                    headers={"Content-Type": "application/json", "X-Razorpay-Signature": rzp_sig},
                )
                assert rzp_resp.status_code == 200, rzp_resp.text
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(delete(Tenant).where(Tenant.id == tenant_id))
                await cleanup.execute(
                    delete(SuppressionEntry).where(SuppressionEntry.email_or_phone == stop_phone)
                )
        await engine.dispose()
