"""Native HubSpot Free CRM v3 and SSRF-validated client CRM webhook sync bridge."""

import hashlib
import hmac
import json
from uuid import UUID

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Lead
from app.db.session import tenant_db_session
from app.schemas.integrations import CRMSyncResponse
from app.services.crawler.ssrf import validate_public_url
from app.services.integrations.tenant_integrations import load_encrypted_integrations


async def sync_lead_to_crm(
    *,
    tenant: Tenant,
    lead_id: UUID,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> CRMSyncResponse:
    """Push a qualified tenant lead to HubSpot Free or an SSRF-validated client CRM webhook."""
    integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)

    async with tenant_db_session(session_factory, tenant.id) as session:
        lead = (await session.execute(select(Lead).where(Lead.id == lead_id))).scalar_one_or_none()
        if lead is None:
            raise ValueError("Lead not found for this tenant.")

        lead_payload = {
            "lead_id": str(lead.id),
            "tenant_slug": tenant.slug,
            "name": lead.name,
            "email": lead.email,
            "phone": lead.phone,
            "score": lead.score,
            "status": lead.status,
            "source_tag": lead.source_tag,
            "qualification": lead.qualification_json,
        }

    external_id: str | None = None
    provider = "none"

    if integrations.hubspot_private_app_token:
        provider = "hubspot"
        resp = await http_client.post(
            "https://api.hubapi.com/crm/v3/objects/contacts",
            headers={
                "Authorization": f"Bearer {integrations.hubspot_private_app_token}",
                "Content-Type": "application/json",
            },
            json={
                "properties": {
                    "email": lead_payload["email"] or "",
                    "firstname": lead_payload["name"] or "",
                    "phone": lead_payload["phone"] or "",
                }
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        external_id = str(resp.json().get("id", ""))
    elif integrations.client_crm_webhook_url:
        provider = "client_webhook"
        safe_url = await validate_public_url(integrations.client_crm_webhook_url)
        body_bytes = json.dumps(lead_payload).encode("utf-8")
        sig = hmac.new(
            settings.jwt_secret_key.get_secret_value().encode("utf-8"),
            body_bytes,
            hashlib.sha256,
        ).hexdigest()
        resp = await http_client.post(
            safe_url,
            headers={
                "Content-Type": "application/json",
                "X-AABE-Signature-256": f"sha256={sig}",
            },
            content=body_bytes,
            timeout=10.0,
        )
        resp.raise_for_status()
        external_id = str(resp.json().get("id") or "webhook-accepted")
    else:
        return CRMSyncResponse(lead_id=lead_id, synced=False, provider="unconfigured")

    async with tenant_db_session(session_factory, tenant.id) as session:
        lead = (await session.execute(select(Lead).where(Lead.id == lead_id))).scalar_one()
        lead.crm_external_id = external_id

    return CRMSyncResponse(
        lead_id=lead_id,
        synced=True,
        provider=provider,
        crm_external_id=external_id,
    )
