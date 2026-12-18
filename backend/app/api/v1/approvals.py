"""Human Approval Queue & Global Suppression List API endpoints with idempotent dispatch."""

import hashlib
import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AdminOperatorDep, CurrentOperatorDep, DbSessionDep, SettingsDep
from app.core.config import Settings
from app.db.models.global_models import ApprovalItem, SuppressionEntry, Tenant
from app.schemas.approvals import (
    ApprovalItemResponse,
    ApprovalItemType,
    ApprovalStatus,
    SuppressionCreateRequest,
    SuppressionResponse,
)
from app.services.crawler.ssrf import SSRFError, validate_public_url
from app.services.crm import (
    CRMAdapterError,
    CRMDealCreatePayload,
    build_crm_adapter,
)
from app.services.integrations.tenant_integrations import load_encrypted_integrations
from app.services.kill_switch import assert_outreach_not_paused
from app.services.workflows.suppression import (
    add_to_suppression_list,
    assert_contact_not_suppressed,
)

router = APIRouter(tags=["approvals"])

_CRM_DISPATCH_TOOLS: frozenset[str] = frozenset(
    {
        "create_crm_deal",
        "submit_return_request",
        "create_support_ticket",
        "create_booking_request",
    }
)


def compute_approval_argument_hash(
    *,
    item_type: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding an approval item to its arguments."""
    canonical = json.dumps(
        {
            "item_type": item_type,
            "tool_name": tool_name,
            "arguments": arguments,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _dispatch_approved_webhook(
    *,
    item: ApprovalItem,
    session: AsyncSession,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> tuple[bool, dict[str, Any]]:
    """Execute a queued trigger_client_webhook action after SSRF validation."""
    if item.tenant_id is None:
        return False, {"dispatched": False, "reason": "no_tenant_id"}

    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == item.tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        return False, {"dispatched": False, "reason": "tenant_not_found"}

    integrations = load_encrypted_integrations(tenant.integrations_encrypted_json, settings)
    webhook_url = (integrations.client_crm_webhook_url or "").strip()
    if not webhook_url:
        return False, {"dispatched": False, "reason": "webhook_url_not_configured"}

    try:
        safe_url = await validate_public_url(webhook_url)
    except SSRFError as exc:
        return False, {"dispatched": False, "reason": f"ssrf_blocked: {exc}"}

    arguments = item.payload_json.get("arguments", {})
    body = {
        "approval_item_id": str(item.id),
        "tenant_id": str(tenant.id),
        "event_name": arguments.get("event_name", "agentic_action"),
        "payload": arguments.get("payload", {}),
        "approved_at": datetime.now(UTC).isoformat(),
    }
    try:
        resp = await http_client.post(safe_url, json=body, timeout=10.0)
        ok = 200 <= resp.status_code < 300
        return ok, {
            "dispatched": ok,
            "http_status": resp.status_code,
            "target_url": safe_url,
        }
    except httpx.HTTPError as exc:
        return False, {"dispatched": False, "reason": f"http_error: {exc.__class__.__name__}"}


async def _dispatch_approved_crm_action(
    *,
    item: ApprovalItem,
    tool_name: str,
    session: AsyncSession,
    settings: Settings,
    http_client: httpx.AsyncClient,
) -> tuple[bool, dict[str, Any]]:
    """Dispatch create_crm_deal, submit_return_request, create_support_ticket, or create_booking_request."""
    if item.tenant_id is None:
        return False, {"dispatched": False, "reason": "no_tenant_id"}

    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == item.tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        return False, {"dispatched": False, "reason": "tenant_not_found"}

    adapter = build_crm_adapter(tenant=tenant, settings=settings, http_client=http_client)
    if adapter is None:
        return False, {"dispatched": False, "reason": "crm_not_configured"}

    raw_args = item.payload_json.get("arguments")
    arguments: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}

    try:
        if tool_name == "create_crm_deal":
            contact_name = str(arguments.get("contact_name") or "").strip()
            contact_email = str(arguments.get("contact_email") or "").strip()
            deal_label = contact_name or contact_email or "Agentic CRM Deal"
            deal_payload = CRMDealCreatePayload(
                deal_name=f"{deal_label} — Wisp Deal",
                amount=(
                    str(arguments["deal_value_usd"])
                    if arguments.get("deal_value_usd") is not None
                    else None
                ),
                contact_email=contact_email or None,
                contact_name=contact_name or None,
                notes=str(arguments["notes"]) if arguments.get("notes") else None,
            )
            write_res = await adapter.create_deal(deal_payload)
        else:
            write_res = await adapter.create_action_record(
                tool_name,
                {
                    "approval_item_id": str(item.id),
                    "tenant_slug": tenant.slug,
                    **arguments,
                },
            )
    except (CRMAdapterError, SSRFError, ValueError) as exc:
        return False, {
            "dispatched": False,
            "provider": adapter.provider_name,
            "reason": str(exc),
        }

    return write_res.ok, {
        "dispatched": write_res.ok,
        "provider": write_res.provider,
        "external_id": write_res.external_id,
        "detail": write_res.detail,
    }


@router.post(
    "/suppression",
    response_model=SuppressionResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_suppression_entry(
    payload: SuppressionCreateRequest,
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> SuppressionEntry:
    """Add an email or phone to the global opt-out suppression list."""
    entry = await add_to_suppression_list(
        session,
        contact=payload.email_or_phone,
        reason=payload.reason,
        jurisdiction=payload.jurisdiction,
    )
    await session.commit()
    return entry


@router.get("/suppression", response_model=list[SuppressionResponse])
async def list_suppression_entries(
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> list[SuppressionEntry]:
    result = await session.execute(
        select(SuppressionEntry).order_by(SuppressionEntry.created_at.desc())
    )
    return list(result.scalars().all())


@router.delete("/suppression/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_suppression_entry(
    entry_id: UUID,
    _admin: AdminOperatorDep,
    session: DbSessionDep,
) -> Response:
    entry = (
        await session.execute(select(SuppressionEntry).where(SuppressionEntry.id == entry_id))
    ).scalar_one_or_none()
    if entry is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Entry not found.")
    await session.delete(entry)
    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/approvals", response_model=list[ApprovalItemResponse])
async def list_approval_items(
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
    item_status: ApprovalStatus | None = Query(default=None, alias="status"),
    item_type: ApprovalItemType | None = Query(default=None),
) -> list[ApprovalItem]:
    """List approval queue items for Operator Console."""
    stmt = select(ApprovalItem).order_by(ApprovalItem.created_at.desc())
    if item_status is not None:
        stmt = stmt.where(ApprovalItem.status == item_status)
    if item_type is not None:
        stmt = stmt.where(ApprovalItem.item_type == item_type)
    return list((await session.execute(stmt)).scalars().all())


@router.post("/approvals/{item_id}/approve", response_model=ApprovalItemResponse)
async def approve_item(
    item_id: UUID,
    request: Request,
    operator: CurrentOperatorDep,
    session: DbSessionDep,
    settings: SettingsDep,
) -> ApprovalItem:
    """Atomically claim a pending queue item (pending -> approved) and dispatch outbound writes once."""
    item = (
        await session.execute(select(ApprovalItem).where(ApprovalItem.id == item_id))
    ).scalar_one_or_none()
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Approval item not found."
        )
    if item.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot approve item in status '{item.status}'.",
        )

    if item.item_type in {"outreach_email", "demo_link", "proposal"}:
        await assert_outreach_not_paused(session)
        contact = item.payload_json.get("prospect_contact")
        if contact:
            await assert_contact_not_suppressed(session, str(contact))

    raw_tool = item.payload_json.get("tool_name")
    tool_name = str(raw_tool) if raw_tool else ""
    raw_args = item.payload_json.get("arguments")
    arguments: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}

    expected_hash = item.payload_json.get("argument_hash")
    computed_hash = compute_approval_argument_hash(
        item_type=item.item_type,
        tool_name=tool_name,
        arguments=arguments,
    )
    if isinstance(expected_hash, str) and expected_hash and expected_hash != computed_hash:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approval item payload integrity check failed (argument hash mismatch).",
        )

    now = datetime.now(UTC)
    claimed_payload = {
        **item.payload_json,
        "argument_hash": computed_hash,
    }

    # Atomic compare-and-swap transition (pending -> approved) prevents double-click / concurrent races
    claim_stmt = (
        update(ApprovalItem)
        .where(ApprovalItem.id == item_id, ApprovalItem.status == "pending")
        .values(
            status="approved",
            reviewed_by=operator.id,
            reviewed_at=now,
            payload_json=claimed_payload,
        )
        .returning(ApprovalItem.id)
    )
    claimed_id = (await session.execute(claim_stmt)).scalar_one_or_none()
    if claimed_id is None:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approval item was already claimed or processed.",
        )
    await session.commit()

    await session.refresh(item)

    if item.item_type in {"agentic_action", "return_request"} and tool_name:
        if tool_name == "trigger_client_webhook":
            executed, exec_result = await _dispatch_approved_webhook(
                item=item,
                session=session,
                settings=settings,
                http_client=request.app.state.http_client,
            )
        elif tool_name in _CRM_DISPATCH_TOOLS:
            executed, exec_result = await _dispatch_approved_crm_action(
                item=item,
                tool_name=tool_name,
                session=session,
                settings=settings,
                http_client=request.app.state.http_client,
            )
        else:
            executed, exec_result = False, {
                "dispatched": False,
                "reason": f"unsupported_tool: {tool_name}",
            }

        item.payload_json = {
            **item.payload_json,
            "argument_hash": computed_hash,
            "execution_result": exec_result,
        }
        if executed:
            item.status = "executed"
        await session.commit()
        await session.refresh(item)

    return item


@router.post("/approvals/{item_id}/reject", response_model=ApprovalItemResponse)
async def reject_item(
    item_id: UUID,
    operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> ApprovalItem:
    """Atomically reject a pending queue item."""
    item = (
        await session.execute(select(ApprovalItem).where(ApprovalItem.id == item_id))
    ).scalar_one_or_none()
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Approval item not found."
        )
    if item.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot reject item in status '{item.status}'.",
        )

    now = datetime.now(UTC)
    claim_stmt = (
        update(ApprovalItem)
        .where(ApprovalItem.id == item_id, ApprovalItem.status == "pending")
        .values(
            status="rejected",
            reviewed_by=operator.id,
            reviewed_at=now,
        )
        .returning(ApprovalItem.id)
    )
    claimed_id = (await session.execute(claim_stmt)).scalar_one_or_none()
    if claimed_id is None:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Approval item was already claimed or processed.",
        )

    await session.commit()
    await session.refresh(item)
    return item
