"""Chatwoot Community Edition (MIT core) human escalation adapter."""

import logging

import httpx

from app.schemas.integrations import TenantIntegrationsUpdateRequest
from app.services.crawler.ssrf import validate_public_url

logger = logging.getLogger(__name__)


async def escalate_to_chatwoot_ce(
    *,
    integrations: TenantIntegrationsUpdateRequest,
    http_client: httpx.AsyncClient,
    contact_identifier: str,
    summary_text: str,
) -> str | None:
    """Create a human handoff conversation in Chatwoot CE (MIT public API only, no /enterprise)."""
    if not (
        integrations.chatwoot_base_url
        and integrations.chatwoot_account_id
        and integrations.chatwoot_inbox_id
        and integrations.chatwoot_api_token
    ):
        return None

    base = integrations.chatwoot_base_url.rstrip("/")
    await validate_public_url(base)
    headers = {
        "api_access_token": integrations.chatwoot_api_token,
        "Content-Type": "application/json",
    }
    url = f"{base}/api/v1/accounts/{integrations.chatwoot_account_id}/conversations"
    try:
        resp = await http_client.post(
            url,
            headers=headers,
            json={
                "source_id": contact_identifier,
                "inbox_id": integrations.chatwoot_inbox_id,
                "message": {"content": summary_text, "message_type": "incoming"},
            },
            timeout=8.0,
        )
        if resp.status_code in {200, 201}:
            return str(resp.json().get("id", ""))
        logger.warning("Chatwoot CE escalation returned HTTP %s", resp.status_code)
    except Exception as exc:
        logger.warning("Chatwoot CE escalation skipped: %s", type(exc).__name__)
    return None
