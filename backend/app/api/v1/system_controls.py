"""Emergency global kill-switch management endpoints (admin-only writes)."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.deps import AdminOperatorDep, CurrentOperatorDep, DbSessionDep
from app.db.models.global_models import SystemControl
from app.schemas.tenants import SystemControlResponse, SystemControlUpdateRequest
from app.services.kill_switch import VALID_CONTROL_KEYS

router = APIRouter(prefix="/system-controls", tags=["system-controls"])


@router.get("", response_model=list[SystemControlResponse])
async def list_system_controls(
    _operator: CurrentOperatorDep,
    session: DbSessionDep,
) -> list[SystemControl]:
    """List current emergency kill-switch states."""
    result = await session.execute(select(SystemControl).order_by(SystemControl.key))
    return list(result.scalars().all())


@router.patch("/{key}", response_model=SystemControlResponse)
async def update_system_control(
    key: str,
    payload: SystemControlUpdateRequest,
    admin: AdminOperatorDep,
    session: DbSessionDep,
) -> SystemControl:
    """Enable or disable a global kill switch (admin only)."""
    if key not in VALID_CONTROL_KEYS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid control key '{key}'. Allowed: {sorted(VALID_CONTROL_KEYS)}",
        )

    control = (
        await session.execute(select(SystemControl).where(SystemControl.key == key))
    ).scalar_one_or_none()
    if control is None:
        control = SystemControl(key=key, enabled=payload.enabled, updated_by=admin.id)
        session.add(control)
    else:
        control.enabled = payload.enabled
        control.updated_by = admin.id
        control.updated_at = datetime.now(UTC)

    await session.commit()
    await session.refresh(control)
    return control
