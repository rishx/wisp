"""Operator API for inspecting allowlisted tools and testing tenant tool RBAC."""

from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select

from app.api.deps import CurrentOperatorDep, DbSessionDep, SettingsDep
from app.db.models.global_models import Tenant
from app.services.tools.registry import (
    TOOL_REGISTRY,
    ToolPermissionError,
    ToolStepLimitError,
    execute_allowlisted_tool,
)

router = APIRouter(tags=["tools"])


class ToolCatalogEntry(BaseModel):
    name: str
    description: str
    requires_approval: bool
    approval_item_type: str


class ToolExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=2, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)
    step_index: int = Field(default=0, ge=0, le=10)


class ToolExecuteResponse(BaseModel):
    tool_name: str
    status: str
    result: dict[str, Any]
    approval_item_id: UUID | None = None


@router.get("/tools", response_model=list[ToolCatalogEntry])
async def list_registered_tools(_operator: CurrentOperatorDep) -> list[ToolCatalogEntry]:
    """List all static allowlisted Python tools supported by Chatbots #8 & #9."""
    return [
        ToolCatalogEntry(
            name=spec.name,
            description=spec.description,
            requires_approval=spec.requires_approval,
            approval_item_type=spec.approval_item_type,
        )
        for spec in TOOL_REGISTRY.values()
    ]


@router.post("/tenants/{tenant_id}/tools/execute", response_model=ToolExecuteResponse)
async def execute_tenant_tool(
    tenant_id: UUID,
    payload: ToolExecuteRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> ToolExecuteResponse:
    """Execute or approval-queue a tool strictly under the tenant's allowlist & step cap."""
    tenant = (
        await global_session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    try:
        outcome = await execute_allowlisted_tool(
            tenant=tenant,
            tool_name=payload.tool_name,
            raw_arguments=payload.arguments,
            step_index=payload.step_index,
            global_session=global_session,
            settings=settings,
            http_client=request.app.state.http_client,
        )
        return ToolExecuteResponse(
            tool_name=outcome.tool_name,
            status=outcome.status,
            result=outcome.result,
            approval_item_id=outcome.approval_item_id,
        )
    except ToolPermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except ToolStepLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
