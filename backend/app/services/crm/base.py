"""Abstract CRM adapter interface with HubSpot v3 and SSRF-guarded Custom Webhook implementations."""

import hashlib
import hmac
import json
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings
from app.db.models.global_models import Tenant
from app.services.crawler.ssrf import SSRFError, validate_public_url
from app.services.integrations.tenant_integrations import load_encrypted_integrations

HUBSPOT_API_BASE = "https://api.hubapi.com"
DEFAULT_CRM_TIMEOUT_SECONDS = 10.0


class CRMNotConfiguredError(RuntimeError):
    """Raised when a workspace has no active CRM integration configured."""


class CRMAdapterError(RuntimeError):
    """Raised when an upstream CRM API or webhook returns an invalid or error response."""


class CRMDealSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    stage: str | None = None
    amount: str | None = None


class CRMContactSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    email: str | None = None
    phone: str | None = None
    company: str | None = None
    open_deals: list[CRMDealSummary] = Field(default_factory=list)
    provider: str


class CRMDealCreatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deal_name: str = Field(min_length=1, max_length=255)
    amount: str | None = Field(default=None, max_length=64)
    stage: str | None = Field(default=None, max_length=128)
    contact_email: str | None = Field(default=None, max_length=255)
    contact_name: str | None = Field(default=None, max_length=255)
    notes: str | None = Field(default=None, max_length=2000)


class CRMWriteResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool
    provider: str
    external_id: str | None = None
    detail: str = ""


class CRMAdapter(ABC):
    """Minimal two-way interface for CRM contact lookup and outbound write actions."""

    provider_name: str

    @abstractmethod
    async def lookup_contact(self, query: str) -> CRMContactSummary | None:
        """Look up a contact by email, phone, or name and return minimal summary + open deals."""

    @abstractmethod
    async def create_deal(self, payload: CRMDealCreatePayload) -> CRMWriteResult:
        """Create a deal/opportunity in the configured CRM."""

    @abstractmethod
    async def create_action_record(
        self,
        action_type: str,
        payload: dict[str, Any],
    ) -> CRMWriteResult:
        """Dispatch a structured outbound write action (ticket, return, booking, or custom event)."""


class HubSpotAdapter(CRMAdapter):
    """HubSpot CRM v3 adapter using Private App Bearer authentication."""

    provider_name = "hubspot"

    def __init__(
        self,
        *,
        access_token: str,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = DEFAULT_CRM_TIMEOUT_SECONDS,
        base_url: str = HUBSPOT_API_BASE,
    ) -> None:
        if not access_token or not access_token.strip():
            raise CRMNotConfiguredError("HubSpot Private App token is empty.")
        self._access_token = access_token.strip()
        self._http_client = http_client
        self._timeout = timeout_seconds
        self._base_url = base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    async def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            follow_redirects=False,
        )
        try:
            resp = await client.post(
                url,
                headers=self._headers(),
                json=body,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise CRMAdapterError(f"HubSpot HTTP request failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

        if resp.status_code >= 400:
            raise CRMAdapterError(f"HubSpot API returned HTTP {resp.status_code}.")
        try:
            data = resp.json()
        except ValueError as exc:
            raise CRMAdapterError("HubSpot API returned non-JSON response.") from exc
        if not isinstance(data, dict):
            raise CRMAdapterError("HubSpot API returned unexpected JSON payload.")
        return data

    async def _get_json(self, path: str) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            follow_redirects=False,
        )
        try:
            resp = await client.get(
                url,
                headers=self._headers(),
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise CRMAdapterError(f"HubSpot HTTP GET failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

        if resp.status_code >= 400:
            raise CRMAdapterError(f"HubSpot API returned HTTP {resp.status_code}.")
        try:
            data = resp.json()
        except ValueError as exc:
            raise CRMAdapterError("HubSpot API returned non-JSON response.") from exc
        if not isinstance(data, dict):
            raise CRMAdapterError("HubSpot API returned unexpected JSON payload.")
        return data

    async def _fetch_contact_deals(self, contact_id: str) -> list[CRMDealSummary]:
        try:
            assoc = await self._get_json(
                f"/crm/v3/objects/contacts/{contact_id}/associations/deals"
            )
        except CRMAdapterError:
            return []

        raw_results = assoc.get("results")
        if not isinstance(raw_results, list) or not raw_results:
            return []

        deal_ids = [
            str(item["id"])
            for item in raw_results[:5]
            if isinstance(item, dict) and item.get("id") is not None
        ]
        if not deal_ids:
            return []

        try:
            batch = await self._post_json(
                "/crm/v3/objects/deals/batch/read",
                {
                    "inputs": [{"id": deal_id} for deal_id in deal_ids],
                    "properties": ["dealname", "dealstage", "amount"],
                },
            )
        except CRMAdapterError:
            return []

        deals: list[CRMDealSummary] = []
        for row in batch.get("results", []):
            if not isinstance(row, dict) or row.get("id") is None:
                continue
            props = row.get("properties") if isinstance(row.get("properties"), dict) else {}
            stage = props.get("dealstage")
            if isinstance(stage, str) and stage.lower() in {"closedwon", "closedlost"}:
                continue
            deals.append(
                CRMDealSummary(
                    id=str(row["id"]),
                    name=str(props.get("dealname") or f"Deal #{row['id']}"),
                    stage=str(stage) if stage is not None else None,
                    amount=str(props["amount"]) if props.get("amount") is not None else None,
                )
            )
        return deals

    async def lookup_contact(self, query: str) -> CRMContactSummary | None:
        cleaned = query.strip()
        if not cleaned:
            return None

        properties = ["email", "firstname", "lastname", "phone", "company"]
        if "@" in cleaned:
            search_body: dict[str, Any] = {
                "filterGroups": [
                    {
                        "filters": [
                            {
                                "propertyName": "email",
                                "operator": "EQ",
                                "value": cleaned.lower(),
                            }
                        ]
                    }
                ],
                "properties": properties,
                "limit": 1,
            }
        else:
            search_body = {
                "query": cleaned,
                "properties": properties,
                "limit": 1,
            }

        data = await self._post_json("/crm/v3/objects/contacts/search", search_body)
        results = data.get("results")
        if not isinstance(results, list) or not results:
            return None

        record = results[0]
        if not isinstance(record, dict) or record.get("id") is None:
            return None

        contact_id = str(record["id"])
        props = record.get("properties") if isinstance(record.get("properties"), dict) else {}
        first = str(props.get("firstname") or "").strip()
        last = str(props.get("lastname") or "").strip()
        full_name = f"{first} {last}".strip() or str(props.get("email") or contact_id)
        open_deals = await self._fetch_contact_deals(contact_id)

        return CRMContactSummary(
            id=contact_id,
            name=full_name,
            email=str(props["email"]) if props.get("email") else None,
            phone=str(props["phone"]) if props.get("phone") else None,
            company=str(props["company"]) if props.get("company") else None,
            open_deals=open_deals,
            provider=self.provider_name,
        )

    async def create_deal(self, payload: CRMDealCreatePayload) -> CRMWriteResult:
        properties: dict[str, Any] = {"dealname": payload.deal_name}
        if payload.amount is not None:
            properties["amount"] = payload.amount
        if payload.stage is not None:
            properties["dealstage"] = payload.stage

        data = await self._post_json("/crm/v3/objects/deals", {"properties": properties})
        external_id = str(data.get("id") or "")
        return CRMWriteResult(
            ok=True,
            provider=self.provider_name,
            external_id=external_id or None,
            detail="HubSpot deal created.",
        )

    async def create_action_record(
        self,
        action_type: str,
        payload: dict[str, Any],
    ) -> CRMWriteResult:
        note_body = f"[{action_type}] {json.dumps(payload, default=str, sort_keys=True)}"
        timestamp_ms = int(datetime.now(UTC).timestamp() * 1000)
        data = await self._post_json(
            "/crm/v3/objects/notes",
            {
                "properties": {
                    "hs_timestamp": str(timestamp_ms),
                    "hs_note_body": note_body[:65000],
                }
            },
        )
        external_id = str(data.get("id") or "")
        return CRMWriteResult(
            ok=True,
            provider=self.provider_name,
            external_id=external_id or None,
            detail=f"HubSpot engagement recorded for {action_type}.",
        )


class CustomWebhookAdapter(CRMAdapter):
    """SSRF-guarded, HMAC-SHA256-signed REST/Webhook CRM adapter."""

    provider_name = "client_webhook"

    def __init__(
        self,
        *,
        webhook_url: str,
        signing_secret: str,
        tenant_slug: str,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = DEFAULT_CRM_TIMEOUT_SECONDS,
    ) -> None:
        if not webhook_url or not webhook_url.strip():
            raise CRMNotConfiguredError("Custom CRM webhook URL is empty.")
        if not signing_secret:
            raise CRMNotConfiguredError("Webhook signing secret is required.")
        self._webhook_url = webhook_url.strip()
        self._signing_secret = signing_secret
        self._tenant_slug = tenant_slug
        self._http_client = http_client
        self._timeout = timeout_seconds

    def _sign_body(self, body_bytes: bytes) -> str:
        digest = hmac.new(
            self._signing_secret.encode("utf-8"),
            body_bytes,
            hashlib.sha256,
        ).hexdigest()
        return f"sha256={digest}"

    async def _post_signed(self, envelope: dict[str, Any]) -> dict[str, Any]:
        safe_url = await validate_public_url(self._webhook_url)
        body_bytes = json.dumps(envelope, default=str, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-AABE-Signature-256": self._sign_body(body_bytes),
        }

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout),
            follow_redirects=False,
        )
        try:
            resp = await client.post(
                safe_url,
                headers=headers,
                content=body_bytes,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise CRMAdapterError(f"Custom CRM webhook request failed: {exc}") from exc
        finally:
            if owns_client:
                await client.aclose()

        if resp.status_code in {301, 302, 303, 307, 308}:
            raise SSRFError(
                f"Custom CRM webhook attempted HTTP {resp.status_code} redirect, which is blocked."
            )
        if resp.status_code >= 400:
            raise CRMAdapterError(f"Custom CRM webhook returned HTTP {resp.status_code}.")

        if not resp.content:
            return {}
        try:
            data = resp.json()
        except ValueError as exc:
            raise CRMAdapterError("Custom CRM webhook returned non-JSON response.") from exc
        if not isinstance(data, dict):
            raise CRMAdapterError("Custom CRM webhook returned unexpected JSON payload.")
        return data

    async def lookup_contact(self, query: str) -> CRMContactSummary | None:
        cleaned = query.strip()
        if not cleaned:
            return None

        data = await self._post_signed(
            {
                "action": "lookup_contact",
                "tenant_slug": self._tenant_slug,
                "query": cleaned,
            }
        )
        if data.get("found") is False:
            return None

        raw_contact = data.get("contact") if isinstance(data.get("contact"), dict) else data
        contact_id = raw_contact.get("id")
        if contact_id is None:
            return None

        raw_deals = raw_contact.get("open_deals")
        if not isinstance(raw_deals, list):
            raw_deals = data.get("open_deals") if isinstance(data.get("open_deals"), list) else []

        deals = [
            CRMDealSummary(
                id=str(item["id"]),
                name=str(item.get("name") or f"Deal #{item['id']}"),
                stage=str(item["stage"]) if item.get("stage") is not None else None,
                amount=str(item["amount"]) if item.get("amount") is not None else None,
            )
            for item in raw_deals
            if isinstance(item, dict) and item.get("id") is not None
        ]

        return CRMContactSummary(
            id=str(contact_id),
            name=str(raw_contact.get("name") or raw_contact.get("email") or contact_id),
            email=str(raw_contact["email"]) if raw_contact.get("email") else None,
            phone=str(raw_contact["phone"]) if raw_contact.get("phone") else None,
            company=str(raw_contact["company"]) if raw_contact.get("company") else None,
            open_deals=deals,
            provider=self.provider_name,
        )

    async def create_deal(self, payload: CRMDealCreatePayload) -> CRMWriteResult:
        data = await self._post_signed(
            {
                "action": "create_deal",
                "tenant_slug": self._tenant_slug,
                "deal": payload.model_dump(exclude_none=True),
            }
        )
        external_id = str(data.get("id") or data.get("external_id") or "webhook-accepted")
        return CRMWriteResult(
            ok=True,
            provider=self.provider_name,
            external_id=external_id,
            detail="Custom CRM webhook deal accepted.",
        )

    async def create_action_record(
        self,
        action_type: str,
        payload: dict[str, Any],
    ) -> CRMWriteResult:
        data = await self._post_signed(
            {
                "action": action_type,
                "tenant_slug": self._tenant_slug,
                "payload": payload,
            }
        )
        external_id = str(data.get("id") or data.get("external_id") or "webhook-accepted")
        return CRMWriteResult(
            ok=True,
            provider=self.provider_name,
            external_id=external_id,
            detail=f"Custom CRM webhook accepted {action_type}.",
        )


def build_crm_adapter(
    *,
    tenant: Tenant,
    settings: Settings,
    http_client: httpx.AsyncClient | None = None,
) -> CRMAdapter | None:
    """Instantiate the workspace's active CRMAdapter from Fernet-encrypted integration settings."""
    integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)
    if integrations.hubspot_private_app_token:
        return HubSpotAdapter(
            access_token=integrations.hubspot_private_app_token,
            http_client=http_client,
        )
    if integrations.client_crm_webhook_url:
        return CustomWebhookAdapter(
            webhook_url=integrations.client_crm_webhook_url,
            signing_secret=settings.jwt_secret_key.get_secret_value(),
            tenant_slug=tenant.slug,
            http_client=http_client,
        )
    return None
