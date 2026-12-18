"""Two-way CRM adapter layer (HubSpot v3 and SSRF-guarded Custom Webhook)."""

from app.services.crm.base import (
    CRMAdapter,
    CRMAdapterError,
    CRMContactSummary,
    CRMDealCreatePayload,
    CRMDealSummary,
    CRMNotConfiguredError,
    CRMWriteResult,
    CustomWebhookAdapter,
    HubSpotAdapter,
    build_crm_adapter,
)

__all__ = [
    "CRMAdapter",
    "CRMAdapterError",
    "CRMContactSummary",
    "CRMDealCreatePayload",
    "CRMDealSummary",
    "CRMNotConfiguredError",
    "CRMWriteResult",
    "CustomWebhookAdapter",
    "HubSpotAdapter",
    "build_crm_adapter",
]
