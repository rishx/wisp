"""Read-only Shopify & WooCommerce order lookup adapter with customer ownership verification."""

from typing import Any

import httpx

from app.schemas.integrations import TenantIntegrationsUpdateRequest
from app.services.crawler.ssrf import validate_public_url


async def lookup_store_order(
    *,
    integrations: TenantIntegrationsUpdateRequest,
    http_client: httpx.AsyncClient,
    order_number: str,
    customer_email_or_phone: str,
) -> dict[str, Any]:
    """Fetch read-only order tracking after verifying the caller owns the order email/phone."""
    norm_contact = customer_email_or_phone.strip().lower()
    clean_order = order_number.strip().lstrip("#")

    if integrations.shopify_store_domain and integrations.shopify_access_token:
        domain = integrations.shopify_store_domain.strip().removeprefix("https://").rstrip("/")
        url = f"https://{domain}/admin/api/2025-01/orders.json"
        await validate_public_url(url)
        resp = await http_client.get(
            url,
            headers={"X-Shopify-Access-Token": integrations.shopify_access_token},
            params={"name": f"#{clean_order}", "status": "any"},
            timeout=10.0,
        )
        resp.raise_for_status()
        orders = resp.json().get("orders") or []
        if not orders:
            return {"found": False, "message": f"Order #{clean_order} was not found."}
        order = orders[0]
        owner_email = str(order.get("email") or "").strip().lower()
        owner_phone = str(order.get("phone") or "").strip().lower()
        if norm_contact not in {owner_email, owner_phone}:
            return {
                "found": False,
                "message": "Order verification failed. Please check the email or phone used at checkout.",
            }
        return {
            "found": True,
            "provider": "shopify",
            "order_number": order.get("name"),
            "financial_status": order.get("financial_status"),
            "fulfillment_status": order.get("fulfillment_status") or "unfulfilled",
            "total_price": order.get("total_price"),
            "currency": order.get("currency"),
        }

    if (
        integrations.woocommerce_base_url
        and integrations.woocommerce_consumer_key
        and integrations.woocommerce_consumer_secret
    ):
        base = integrations.woocommerce_base_url.rstrip("/")
        url = f"{base}/wp-json/wc/v3/orders/{clean_order}"
        await validate_public_url(url)
        resp = await http_client.get(
            url,
            auth=(integrations.woocommerce_consumer_key, integrations.woocommerce_consumer_secret),
            timeout=10.0,
        )
        if resp.status_code == 404:
            return {"found": False, "message": f"Order #{clean_order} was not found."}
        resp.raise_for_status()
        order = resp.json()
        billing = order.get("billing") or {}
        owner_email = str(billing.get("email") or "").strip().lower()
        owner_phone = str(billing.get("phone") or "").strip().lower()
        if norm_contact not in {owner_email, owner_phone}:
            return {
                "found": False,
                "message": "Order verification failed. Please check the email or phone used at checkout.",
            }
        return {
            "found": True,
            "provider": "woocommerce",
            "order_number": str(order.get("number") or clean_order),
            "status": order.get("status"),
            "total_price": order.get("total"),
            "currency": order.get("currency"),
        }

    return {
        "found": False,
        "provider": "unconfigured",
        "message": "No Shopify or WooCommerce store credentials are configured for this tenant.",
    }
