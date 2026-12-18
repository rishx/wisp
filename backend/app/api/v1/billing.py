"""Signed Razorpay (India UPI/GST) & Stripe subscription billing webhooks."""

import hashlib
import hmac
import time

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import select

from app.api.deps import DbSessionDep, SettingsDep
from app.db.models.global_models import Tenant
from app.services.integrations.tenant_integrations import verify_hmac_sha256_signature

router = APIRouter(prefix="/webhooks", tags=["billing"])


def verify_stripe_signature(
    *,
    raw_body: bytes,
    secret: str,
    sig_header: str | None,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify Stripe-Signature header (`t=<ts>,v1=<hex>`) with 5-minute replay protection."""
    if not secret or not sig_header:
        return False
    parts: dict[str, str] = {}
    for item in sig_header.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            parts[k.strip()] = v.strip()
    ts_str = parts.get("t")
    v1 = parts.get("v1")
    if not (ts_str and v1 and ts_str.isdigit()):
        return False
    if abs(int(time.time()) - int(ts_str)) > tolerance_seconds:
        return False
    signed_payload = f"{ts_str}.".encode() + raw_body
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, v1.lower())


@router.post("/razorpay")
async def razorpay_webhook(
    request: Request,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> dict[str, str]:
    """Verify X-Razorpay-Signature HMAC-SHA256 and sync tenant active status."""
    raw_body = await request.body()
    sig = request.headers.get("x-razorpay-signature")
    secret = settings.razorpay_webhook_secret.get_secret_value()
    if not verify_hmac_sha256_signature(raw_body=raw_body, secret=secret, received_signature=sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing Razorpay webhook signature.",
        )

    data = await request.json()
    event = str(data.get("event") or "")
    notes = (((data.get("payload") or {}).get("subscription") or {}).get("entity") or {}).get(
        "notes"
    ) or {}
    tenant_slug = notes.get("tenant_slug")

    if tenant_slug:
        tenant = (
            await global_session.execute(select(Tenant).where(Tenant.slug == str(tenant_slug)))
        ).scalar_one_or_none()
        if tenant is not None:
            if event in {"subscription.halted", "subscription.cancelled"}:
                tenant.is_active = False
            elif event in {"subscription.charged", "subscription.activated"}:
                tenant.is_active = True
            await global_session.commit()

    return {"status": "ok", "provider": "razorpay", "event": event}


@router.post("/stripe")
async def stripe_webhook(
    request: Request,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> dict[str, str]:
    """Verify Stripe-Signature HMAC + timestamp replay check and sync tenant status."""
    raw_body = await request.body()
    sig = request.headers.get("stripe-signature")
    secret = settings.stripe_webhook_secret.get_secret_value()
    if not verify_stripe_signature(raw_body=raw_body, secret=secret, sig_header=sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Stripe webhook signature.",
        )

    data = await request.json()
    event_type = str(data.get("type") or "")
    metadata = ((data.get("data") or {}).get("object") or {}).get("metadata") or {}
    tenant_slug = metadata.get("tenant_slug")

    if tenant_slug:
        tenant = (
            await global_session.execute(select(Tenant).where(Tenant.slug == str(tenant_slug)))
        ).scalar_one_or_none()
        if tenant is not None:
            if event_type in {"customer.subscription.deleted", "invoice.payment_failed"}:
                tenant.is_active = False
            elif event_type in {"invoice.paid", "customer.subscription.created"}:
                tenant.is_active = True
            await global_session.commit()

    return {"status": "ok", "provider": "stripe", "event": event_type}
