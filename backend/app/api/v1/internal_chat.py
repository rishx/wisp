"""Internal Business Workspace: employee provisioning, login, and internal RAG chat."""

from uuid import UUID

import jwt
from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import BearerDep, CurrentOperatorDep, DbSessionDep, SettingsDep
from app.api.v1.chat import LLMClientDep
from app.api.v1.documents import EmbedderDep
from app.core.security import (
    create_tenant_user_token,
    decode_tenant_user_token,
    hash_password,
    verify_password,
)
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import TenantUser
from app.db.session import tenant_db_session
from app.schemas.auth import TokenResponse
from app.schemas.chat import (
    ChatTurnResponse,
    InboundMessage,
    InternalChatRequest,
    TenantUserCreateRequest,
    TenantUserLoginRequest,
    TenantUserResponse,
)
from app.schemas.presets import TenantBotConfig
from app.services.rag.engine import process_inbound_message

router = APIRouter(tags=["internal-bot"])


@router.post(
    "/tenants/{tenant_id}/users",
    response_model=TenantUserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_tenant_user(
    tenant_id: UUID,
    payload: TenantUserCreateRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
) -> TenantUser:
    """Provision an internal employee/manager account inside tenant RLS."""
    tenant = (
        await global_session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    try:
        async with tenant_db_session(session_factory, tenant_id) as session:
            user = TenantUser(
                tenant_id=tenant_id,
                email=payload.email.lower(),
                password_hash=hash_password(payload.password),
                role=payload.role,
                is_active=True,
            )
            session.add(user)
            await session.flush()
            await session.refresh(user)
            return user
    except IntegrityError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An employee with this email already exists for this tenant.",
        ) from exc


@router.post("/internal/{tenant_slug}/login", response_model=TokenResponse)
async def internal_employee_login(
    tenant_slug: str,
    payload: TenantUserLoginRequest,
    request: Request,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> TokenResponse:
    """Authenticate an employee for an internal_auth tenant and mint a tenant-scoped JWT."""
    tenant = (
        await global_session.execute(
            select(Tenant).where(Tenant.slug == tenant_slug, Tenant.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    bot_config = TenantBotConfig.model_validate(tenant.bot_config_json)
    if bot_config.access_mode != "internal_auth":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tenant is not configured for internal employee authentication.",
        )

    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    async with tenant_db_session(session_factory, tenant.id) as session:
        user = (
            await session.execute(
                select(TenantUser).where(TenantUser.email == payload.email.lower())
            )
        ).scalar_one_or_none()

    if (
        user is None
        or not user.is_active
        or not verify_password(payload.password, user.password_hash)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid employee email or password.",
        )

    token, ttl = create_tenant_user_token(
        user_id=user.id,
        tenant_id=tenant.id,
        role=user.role,
        settings=settings,
    )
    return TokenResponse(access_token=token, expires_in_seconds=ttl)


@router.post("/internal/{tenant_slug}/chat", response_model=ChatTurnResponse)
async def internal_employee_chat(
    tenant_slug: str,
    payload: InternalChatRequest,
    request: Request,
    credentials: BearerDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    llm_client: LLMClientDep,
) -> ChatTurnResponse:
    """Authenticated employee RAG chat endpoint."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing employee Bearer token.",
        )
    try:
        claims = decode_tenant_user_token(credentials.credentials, settings)
        token_tenant_id = UUID(str(claims["tenant_id"]))
        user_id = str(claims["sub"])
    except (jwt.PyJWTError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired employee token.",
        ) from exc

    tenant = (
        await global_session.execute(
            select(Tenant).where(Tenant.slug == tenant_slug, Tenant.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if tenant is None or tenant.id != token_tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Employee token is not authorized for this tenant.",
        )

    inbound = InboundMessage(
        tenant_id=tenant.id,
        channel="internal",
        external_user_id=user_id,
        text=payload.text,
        conversation_id=payload.conversation_id,
    )
    return await process_inbound_message(
        inbound=inbound,
        session_factory=request.app.state.db_session_factory,
        settings=settings,
        http_client=request.app.state.http_client,
        embedder=embedder,
        llm_client=llm_client,
    )
