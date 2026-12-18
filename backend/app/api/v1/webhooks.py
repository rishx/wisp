"""Signed Cal.com webhook receiver, tenant integrations config & CRM lead sync endpoints."""

from datetime import UTC, datetime
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import CurrentOperatorDep, DbSessionDep, SettingsDep
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Conversation, Lead
from app.db.session import tenant_db_session
from app.schemas.integrations import (
    CalcomWebhookAck,
    CRMSyncResponse,
    DueReminderPayload,
    TenantIntegrationsStatusResponse,
    TenantIntegrationsUpdateRequest,
)
from app.services.crawler.ssrf import SSRFError
from app.services.integrations.crm_sync import sync_lead_to_crm
from app.services.integrations.tenant_integrations import (
    load_encrypted_integrations,
    serialize_encrypted_integrations,
    verify_hmac_sha256_signature,
)
from app.workers.reminders import schedule_appointment_reminder

router = APIRouter(tags=["webhooks"])


@router.put(
    "/tenants/{tenant_id}/integrations",
    response_model=TenantIntegrationsStatusResponse,
)
async def update_tenant_integrations(
    tenant_id: UUID,
    payload: TenantIntegrationsUpdateRequest,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> TenantIntegrationsStatusResponse:
    """Encrypt and store HubSpot, client CRM webhook, and Cal.com credentials for a tenant."""
    tenant = (
        await global_session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    tenant.integrations_encrypted_json = serialize_encrypted_integrations(payload, settings)
    await global_session.commit()
    return TenantIntegrationsStatusResponse(
        tenant_id=tenant.id,
        has_hubspot_token=bool(payload.hubspot_private_app_token),
        has_client_crm_webhook=bool(payload.client_crm_webhook_url),
        has_calcom_secret=bool(payload.calcom_webhook_secret),
        calcom_booking_url=payload.calcom_booking_url,
    )


@router.post("/tenants/{tenant_id}/leads/{lead_id}/sync-crm", response_model=CRMSyncResponse)
async def trigger_lead_crm_sync(
    tenant_id: UUID,
    lead_id: UUID,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> CRMSyncResponse:
    """Sync a tenant lead to HubSpot Free or SSRF-validated client CRM webhook."""
    tenant = (
        await global_session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    try:
        return await sync_lead_to_crm(
            tenant=tenant,
            lead_id=lead_id,
            session_factory=request.app.state.db_session_factory,
            settings=settings,
            http_client=request.app.state.http_client,
        )
    except SSRFError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/webhooks/calcom/{tenant_slug}", response_model=CalcomWebhookAck)
async def receive_calcom_webhook(
    tenant_slug: str,
    request: Request,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> CalcomWebhookAck:
    """Verify Cal.com X-Cal-Signature-256 HMAC, update lead/stage under RLS & schedule reminder."""
    tenant = (
        await global_session.execute(
            select(Tenant).where(Tenant.slug == tenant_slug, Tenant.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)
    raw_body = await request.body()
    sig = request.headers.get("x-cal-signature-256")
    if not verify_hmac_sha256_signature(
        raw_body=raw_body,
        secret=integrations.calcom_webhook_secret or "",
        received_signature=sig,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Cal.com webhook signature.",
        )

    data = await request.json()
    trigger_event = str(data.get("triggerEvent", "UNKNOWN")).upper()
    payload = data.get("payload") or {}
    attendees = payload.get("attendees") or [{}]
    attendee = attendees[0] if attendees else {}
    attendee_email = str(attendee.get("email") or "").strip().lower()
    attendee_name = str(attendee.get("name") or "Booked Prospect").strip()
    start_str = payload.get("startTime")

    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    lead_id: UUID | None = None
    reminder_scheduled = False

    if trigger_event == "BOOKING_CREATED":
        async with tenant_db_session(session_factory, tenant.id) as session:
            lead = None
            if attendee_email:
                lead = (
                    await session.execute(select(Lead).where(Lead.email == attendee_email))
                ).scalar_one_or_none()
            if lead is None:
                lead = Lead(
                    tenant_id=tenant.id,
                    name=attendee_name,
                    email=attendee_email or None,
                    source_tag="calcom_webhook",
                    score=95,
                    status="booked",
                    qualification_json={"calcom_start_time": start_str},
                )
                session.add(lead)
                await session.flush()
            else:
                lead.status = "booked"
                lead.score = max(lead.score, 95)

            lead_id = lead.id
            if lead.conversation_id is not None:
                conv = (
                    await session.execute(
                        select(Conversation).where(Conversation.id == lead.conversation_id)
                    )
                ).scalar_one_or_none()
                if conv is not None:
                    conv.stage = "booked"

        if start_str:
            start_dt = datetime.fromisoformat(str(start_str).replace("Z", "+00:00"))
            await schedule_appointment_reminder(
                valkey=request.app.state.valkey,
                payload=DueReminderPayload(
                    tenant_id=str(tenant.id),
                    tenant_name=tenant.name,
                    attendee_name=attendee_name,
                    attendee_email=attendee_email or "unknown@example.com",
                    start_time=start_dt.astimezone(UTC),
                ),
            )
            reminder_scheduled = True

    elif trigger_event == "BOOKING_CANCELLED" and attendee_email:
        async with tenant_db_session(session_factory, tenant.id) as session:
            lead = (
                await session.execute(select(Lead).where(Lead.email == attendee_email))
            ).scalar_one_or_none()
            if lead is not None:
                lead.status = "cancelled"
                lead_id = lead.id

    return CalcomWebhookAck(
        status="ok",
        event=trigger_event,
        lead_id=lead_id,
        reminder_scheduled=reminder_scheduled,
    )
