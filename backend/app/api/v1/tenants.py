"""Tenant CRUD, 10-Preset catalog, and live capability-flag switching endpoints."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.api.deps import AdminOperatorDep, CurrentOperatorDep, DbSessionDep
from app.core.preset_loader import build_bot_config, list_presets
from app.db.models.global_models import Tenant
from app.schemas.presets import PresetDefinition, TenantBotConfig
from app.schemas.tenants import TenantCreateRequest, TenantResponse, TenantUpdateRequest

router = APIRouter(tags=["tenants"])


@router.get("/presets", response_model=list[PresetDefinition])
async def get_all_presets(_operator: CurrentOperatorDep) -> list[PresetDefinition]:
    """Return all 10 typed YAML chatbot presets."""
    return list_presets()


@router.post("/tenants", response_model=TenantResponse, status_code=status.HTTP_201_CREATED)
async def create_tenant(
    payload: TenantCreateRequest,
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> Tenant:
    """Provision a new tenant from any of the 10 YAML presets + optional capability toggles."""
    try:
        preset, bot_config = build_bot_config(
            payload.bot_preset,
            capability_overrides=payload.capability_overrides,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    tenant = Tenant(
        slug=payload.slug,
        name=payload.name,
        bot_preset=preset.preset_id,
        bot_config_json=bot_config,
        allowed_domains=payload.allowed_domains,
        branding_json=payload.branding_json,
        business_hours_json=payload.business_hours_json,
        excluded_contacts=payload.excluded_contacts,
        system_prompt_overrides=payload.system_prompt_overrides,
        confidence_threshold=(
            payload.confidence_threshold
            if payload.confidence_threshold is not None
            else preset.default_confidence_threshold
        ),
        monthly_retainer_cents=payload.monthly_retainer_cents,
        monthly_llm_budget_usd=payload.monthly_llm_budget_usd,
        is_demo=payload.is_demo,
        expires_at=payload.expires_at,
    )
    session.add(tenant)
    try:
        await session.commit()
    except IntegrityError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Tenant slug '{payload.slug}' already exists.",
        ) from exc

    await session.refresh(tenant)
    return tenant


@router.get("/tenants", response_model=list[TenantResponse])
async def list_tenants(
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
    include_inactive: bool = Query(default=False),
) -> list[Tenant]:
    """List tenants ordered newest-first."""
    stmt = select(Tenant).order_by(Tenant.created_at.desc())
    if not include_inactive:
        stmt = stmt.where(Tenant.is_active.is_(True))
    return list((await session.execute(stmt)).scalars().all())


@router.get("/tenants/{tenant_id}", response_model=TenantResponse)
async def get_tenant(
    tenant_id: UUID,
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> Tenant:
    """Fetch a single tenant by UUID."""
    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")
    return tenant


@router.patch("/tenants/{tenant_id}", response_model=TenantResponse)
async def update_tenant(
    tenant_id: UUID,
    payload: TenantUpdateRequest,
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> Tenant:
    """Update tenant fields, switch presets, or toggle capability flags without touching code."""
    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    # Handle preset switching and/or capability flag toggles deterministically
    if payload.bot_preset is not None:
        try:
            preset, merged_config = build_bot_config(
                payload.bot_preset,
                capability_overrides=payload.capability_overrides,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        tenant.bot_preset = preset.preset_id
        tenant.bot_config_json = merged_config
        if payload.confidence_threshold is None:
            tenant.confidence_threshold = preset.default_confidence_threshold
    elif payload.bot_config_json is not None:
        tenant.bot_config_json = payload.bot_config_json.model_dump()
    elif payload.capability_overrides is not None:
        current = TenantBotConfig.model_validate(tenant.bot_config_json).model_dump()
        current["capabilities"].update(payload.capability_overrides)
        tenant.bot_config_json = TenantBotConfig.model_validate(current).model_dump()

    # Apply scalar field updates
    scalar_fields = (
        "name",
        "is_active",
        "allowed_domains",
        "branding_json",
        "business_hours_json",
        "excluded_contacts",
        "system_prompt_overrides",
        "confidence_threshold",
        "monthly_retainer_cents",
        "monthly_llm_budget_usd",
    )
    for field in scalar_fields:
        val = getattr(payload, field)
        if val is not None:
            setattr(tenant, field, val)

    await session.commit()
    await session.refresh(tenant)
    return tenant


@router.delete("/tenants/{tenant_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_tenant(
    tenant_id: UUID,
    _admin: AdminOperatorDep,
    session: DbSessionDep,
    hard_delete: bool = Query(default=False),
) -> Response:
    """Deactivate a tenant (default) or permanently delete it with CASCADE (admin only)."""
    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    if hard_delete:
        await session.delete(tenant)
    else:
        tenant.is_active = False

    await session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
