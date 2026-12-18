"""Unit tests for Sub-Phase 2.1: Two-way CRM Adapter Layer & SSRF guards."""

import hashlib
import hmac
import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.schemas.integrations import TenantIntegrationsUpdateRequest
from app.services.crawler.ssrf import SSRFError
from app.services.crm import (
    CRMDealCreatePayload,
    CustomWebhookAdapter,
    HubSpotAdapter,
    build_crm_adapter,
)
from app.services.integrations.tenant_integrations import serialize_encrypted_integrations


def _test_settings() -> Settings:
    return Settings(
        jwt_secret_key="unit-test-jwt-secret-key-at-least-32-chars",
        secrets_encryption_key="unit-test-fernet-secret-key-at-least-32-chars",
    )


def test_build_crm_adapter_resolves_from_encrypted_tenant_config() -> None:
    settings = _test_settings()

    empty_tenant = SimpleNamespace(slug="acme", integrations_encrypted_json=None)
    assert build_crm_adapter(tenant=empty_tenant, settings=settings) is None

    hs_cipher = serialize_encrypted_integrations(
        TenantIntegrationsUpdateRequest(hubspot_private_app_token="pat-na1-test-token"),
        settings,
    )
    hs_tenant = SimpleNamespace(slug="acme", integrations_encrypted_json=hs_cipher)
    hs_adapter = build_crm_adapter(tenant=hs_tenant, settings=settings)
    assert isinstance(hs_adapter, HubSpotAdapter)

    wh_cipher = serialize_encrypted_integrations(
        TenantIntegrationsUpdateRequest(client_crm_webhook_url="https://93.184.216.34/crm-hook"),
        settings,
    )
    wh_tenant = SimpleNamespace(slug="acme", integrations_encrypted_json=wh_cipher)
    wh_adapter = build_crm_adapter(tenant=wh_tenant, settings=settings)
    assert isinstance(wh_adapter, CustomWebhookAdapter)


async def test_hubspot_adapter_lookup_contact_and_create_deal() -> None:
    captured_requests: list[tuple[str, str, dict[str, object] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        captured_requests.append((request.method, request.url.path, body))
        assert request.headers.get("Authorization") == "Bearer pat-test-123"

        if request.url.path == "/crm/v3/objects/contacts/search":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "101",
                            "properties": {
                                "email": "priya@example.com",
                                "firstname": "Priya",
                                "lastname": "Sharma",
                                "phone": "+919876543210",
                                "company": "Acme Labs",
                            },
                        }
                    ]
                },
            )
        if request.url.path == "/crm/v3/objects/contacts/101/associations/deals":
            return httpx.Response(200, json={"results": [{"id": "501"}, {"id": "502"}]})
        if request.url.path == "/crm/v3/objects/deals/batch/read":
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "501",
                            "properties": {
                                "dealname": "Annual Enterprise Plan",
                                "dealstage": "qualifiedtobuy",
                                "amount": "12000",
                            },
                        },
                        {
                            "id": "502",
                            "properties": {
                                "dealname": "Old Pilot",
                                "dealstage": "closedwon",
                                "amount": "2000",
                            },
                        },
                    ]
                },
            )
        if request.url.path == "/crm/v3/objects/deals":
            return httpx.Response(201, json={"id": "909"})
        return httpx.Response(404, json={"message": "not found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = HubSpotAdapter(access_token="pat-test-123", http_client=client)
        contact = await adapter.lookup_contact("Priya@Example.com")
        assert contact is not None
        assert contact.id == "101"
        assert contact.name == "Priya Sharma"
        assert contact.company == "Acme Labs"
        assert len(contact.open_deals) == 1
        assert contact.open_deals[0].id == "501"
        assert contact.open_deals[0].name == "Annual Enterprise Plan"

        deal_res = await adapter.create_deal(
            CRMDealCreatePayload(
                deal_name="Q1 Renewal",
                amount="15000",
                stage="appointmentscheduled",
                contact_email="priya@example.com",
            )
        )
        assert deal_res.ok is True
        assert deal_res.provider == "hubspot"
        assert deal_res.external_id == "909"


async def test_custom_webhook_adapter_signs_payload_and_blocks_ssrf_and_redirects() -> None:
    secret = "webhook-signing-secret-32-chars-min"
    verified_actions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redirect-hook":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/internal"})

        raw_body = request.content
        expected_sig = (
            "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        )
        assert request.headers.get("X-AABE-Signature-256") == expected_sig
        payload = json.loads(raw_body.decode("utf-8"))
        verified_actions.append(payload["action"])

        if payload["action"] == "lookup_contact":
            return httpx.Response(
                200,
                json={
                    "found": True,
                    "contact": {
                        "id": "c-77",
                        "name": "Rohan Verma",
                        "email": "rohan@acme.io",
                        "open_deals": [{"id": "d-11", "name": "Support Retainer", "stage": "open"}],
                    },
                },
            )
        return httpx.Response(200, json={"id": "evt-88"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    ) as client:
        adapter = CustomWebhookAdapter(
            webhook_url="https://93.184.216.34/crm-webhook",
            signing_secret=secret,
            tenant_slug="acme",
            http_client=client,
        )
        contact = await adapter.lookup_contact("rohan@acme.io")
        assert contact is not None
        assert contact.id == "c-77"
        assert contact.open_deals[0].id == "d-11"

        write_res = await adapter.create_action_record(
            "create_support_ticket",
            {"subject": "Invoice question", "priority": "high"},
        )
        assert write_res.ok is True
        assert write_res.external_id == "evt-88"
        assert verified_actions == ["lookup_contact", "create_support_ticket"]

        redirect_adapter = CustomWebhookAdapter(
            webhook_url="https://93.184.216.34/redirect-hook",
            signing_secret=secret,
            tenant_slug="acme",
            http_client=client,
        )
        with pytest.raises(SSRFError):
            await redirect_adapter.create_deal(CRMDealCreatePayload(deal_name="Blocked Redirect"))

        for blocked_url in [
            "http://127.0.0.1:8000/hook",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost/admin",
            "ftp://93.184.216.34/file",
        ]:
            bad_adapter = CustomWebhookAdapter(
                webhook_url=blocked_url,
                signing_secret=secret,
                tenant_slug="acme",
                http_client=client,
            )
            with pytest.raises(SSRFError):
                await bad_adapter.lookup_contact("test@example.com")
