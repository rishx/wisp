"""Compliant Meta WhatsApp Cloud API Webhook with X-Hub-Signature-256 & Pre-AI Gate."""

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from sqlalchemy import delete, select

from app.api.deps import DbSessionDep, SettingsDep
from app.api.v1.chat import LLMClientDep
from app.api.v1.documents import EmbedderDep
from app.db.models.global_models import SuppressionEntry, Tenant
from app.schemas.chat import InboundMessage
from app.services.integrations.tenant_integrations import (
    load_encrypted_integrations,
    verify_hmac_sha256_signature,
)
from app.services.rag.engine import process_inbound_message
from app.services.whatsapp.pre_ai_gate import evaluate_whatsapp_pre_ai_gate
from app.services.workflows.suppression import (
    add_to_suppression_list,
    is_contact_suppressed,
    normalize_contact,
)

router = APIRouter(prefix="/webhooks/whatsapp", tags=["whatsapp"])


@router.get("/{tenant_slug}")
async def verify_whatsapp_webhook(
    tenant_slug: str,
    global_session: DbSessionDep,
    settings: SettingsDep,
    hub_mode: str = Query(default="", alias="hub.mode"),
    hub_verify_token: str = Query(default="", alias="hub.verify_token"),
    hub_challenge: str = Query(default="", alias="hub.challenge"),
) -> Response:
    """Meta Cloud API webhook handshake verification."""
    tenant = (
        await global_session.execute(
            select(Tenant).where(Tenant.slug == tenant_slug, Tenant.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)
    if (
        hub_mode == "subscribe"
        and integrations.whatsapp_verify_token
        and hub_verify_token == integrations.whatsapp_verify_token
    ):
        return Response(content=hub_challenge, media_type="text/plain")
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN, detail="Webhook verify token mismatch."
    )


@router.post("/{tenant_slug}")
async def receive_whatsapp_webhook(
    tenant_slug: str,
    request: Request,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    llm_client: LLMClientDep,
) -> dict[str, object]:
    """Verify X-Hub-Signature-256, run Pre-AI Deterministic Gate, and process inbound 1:1 chats."""
    tenant = (
        await global_session.execute(
            select(Tenant).where(Tenant.slug == tenant_slug, Tenant.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)
    raw_body = await request.body()
    sig = request.headers.get("x-hub-signature-256")
    if not verify_hmac_sha256_signature(
        raw_body=raw_body,
        secret=integrations.whatsapp_app_secret or "",
        received_signature=sig,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Meta X-Hub-Signature-256 signature.",
        )

    body = await request.json()
    processed_actions: list[dict[str, str]] = []

    for entry in body.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value") or {}
            metadata = value.get("metadata") or {}
            business_phone_id = (
                metadata.get("phone_number_id") or integrations.whatsapp_phone_number_id
            )
            for msg in value.get("messages", []):
                sender = str(msg.get("from") or "")
                text_body = str((msg.get("text") or {}).get("body") or "").strip()
                is_group = bool(msg.get("group_id")) or "@g.us" in sender
                if not sender or not text_body:
                    continue

                suppressed = await is_contact_suppressed(global_session, sender)
                decision = evaluate_whatsapp_pre_ai_gate(
                    sender_phone=sender,
                    business_phone_number_id=business_phone_id,
                    message_text=text_body,
                    is_group_message=is_group,
                    excluded_contacts=tenant.excluded_contacts,
                    is_suppressed=suppressed,
                )

                if decision.action == "opt_out":
                    await add_to_suppression_list(
                        global_session,
                        contact=sender,
                        reason="unsubscribe",
                        jurisdiction="IN_DPDP",
                    )
                    await global_session.commit()
                    processed_actions.append({"sender": sender, "action": "opt_out"})
                    continue

                if decision.action == "opt_in":
                    await global_session.execute(
                        delete(SuppressionEntry).where(
                            SuppressionEntry.email_or_phone == normalize_contact(sender)
                        )
                    )
                    await global_session.commit()
                    processed_actions.append({"sender": sender, "action": "opt_in"})
                    continue

                if decision.action != "allow":
                    processed_actions.append({"sender": sender, "action": decision.action})
                    continue

                reply = await process_inbound_message(
                    inbound=InboundMessage(
                        tenant_id=tenant.id,
                        channel="whatsapp",
                        external_user_id=sender,
                        text=text_body,
                        source_tag="whatsapp_cloud",
                    ),
                    session_factory=request.app.state.db_session_factory,
                    settings=settings,
                    http_client=request.app.state.http_client,
                    embedder=embedder,
                    llm_client=llm_client,
                )
                processed_actions.append(
                    {"sender": sender, "action": "replied", "answer": reply.answer}
                )

    return {"status": "ok", "processed": processed_actions}
