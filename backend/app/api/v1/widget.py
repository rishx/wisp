"""Public Shadow DOM widget endpoints protected by scoped tokens, domain allowlist & Valkey RL."""

from uuid import UUID

import jwt
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from app.api.deps import BearerDep, CurrentOperatorDep, DbSessionDep, SettingsDep
from app.api.v1.chat import LLMClientDep
from app.api.v1.documents import EmbedderDep
from app.core.security import create_widget_token, decode_widget_token
from app.db.models.global_models import Tenant
from app.schemas.chat import ChatTurnResponse, InboundMessage
from app.schemas.presets import TenantBotConfig
from app.schemas.widget import (
    WidgetChatRequest,
    WidgetPublicConfigResponse,
    WidgetTokenResponse,
)
from app.services.domain_guard import is_origin_allowed
from app.services.rag.engine import process_inbound_message
from app.services.rag.sse import stream_chat_turn
from app.services.rate_limit import enforce_valkey_rate_limit

router = APIRouter(tags=["widget"])


async def _resolve_widget_tenant(
    *,
    request: Request,
    credentials: BearerDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> tuple[Tenant, TenantBotConfig]:
    """Authenticate widget Bearer token, enforce public_widget access_mode and domain allowlist."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing widget Bearer token.",
        )
    try:
        tenant_id = decode_widget_token(credentials.credentials, settings)
    except (jwt.PyJWTError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired widget token.",
        ) from exc

    tenant = (
        await global_session.execute(
            select(Tenant).where(Tenant.id == tenant_id, Tenant.is_active.is_(True))
        )
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    bot_config = TenantBotConfig.model_validate(tenant.bot_config_json)
    # Critical security check: internal_auth tenants can NEVER be queried via public widget
    if bot_config.access_mode != "public_widget":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This tenant does not allow public widget access.",
        )

    if not is_origin_allowed(
        allowed_domains=tenant.allowed_domains,
        origin_header=request.headers.get("origin"),
        referer_header=request.headers.get("referer"),
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Origin domain is not in this tenant's allowed_domains list.",
        )

    return tenant, bot_config


@router.post("/tenants/{tenant_id}/widget-token", response_model=WidgetTokenResponse)
async def mint_widget_token(
    tenant_id: UUID,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> WidgetTokenResponse:
    """Generate a scoped widget token and ready-to-paste embed snippet for a tenant."""
    tenant = (
        await global_session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")

    token, ttl = create_widget_token(tenant_id=tenant.id, settings=settings)
    api_base = settings.public_api_base_url.rstrip("/")
    snippet = (
        f'<script src="{api_base}/static/widget.iife.js" '
        f'data-api-base="{api_base}" '
        f'data-widget-token="{token}" defer></script>'
    )
    return WidgetTokenResponse(
        tenant_id=tenant.id,
        widget_token=token,
        expires_in_seconds=ttl,
        embed_snippet=snippet,
    )


@router.get("/widget/config", response_model=WidgetPublicConfigResponse)
async def get_widget_config(
    request: Request,
    credentials: BearerDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
) -> WidgetPublicConfigResponse:
    """Return safe public branding for the Shadow DOM widget."""
    tenant, bot_config = await _resolve_widget_tenant(
        request=request,
        credentials=credentials,
        global_session=global_session,
        settings=settings,
    )
    return WidgetPublicConfigResponse(
        tenant_id=tenant.id,
        name=tenant.name,
        bot_preset=tenant.bot_preset,
        branding_json=tenant.branding_json,
        appointment_booking_enabled=bot_config.capabilities.appointment_booking,
    )


@router.post("/widget/chat", response_model=ChatTurnResponse)
async def widget_chat(
    payload: WidgetChatRequest,
    request: Request,
    credentials: BearerDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    llm_client: LLMClientDep,
) -> ChatTurnResponse:
    """Handle one public widget chat turn with Valkey per-tenant/IP rate limiting."""
    tenant, _bot_config = await _resolve_widget_tenant(
        request=request,
        credentials=credentials,
        global_session=global_session,
        settings=settings,
    )

    client_ip = request.client.host if request.client else "unknown"
    await enforce_valkey_rate_limit(
        request.app.state.valkey,
        scope_key=f"widget:{tenant.id}:{client_ip}",
        max_requests=settings.widget_rate_limit_requests,
        window_seconds=settings.widget_rate_limit_window_seconds,
    )

    inbound = InboundMessage(
        tenant_id=tenant.id,
        channel="widget",
        external_user_id=payload.external_user_id,
        text=payload.text,
        source_tag=payload.source_tag,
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


@router.post("/widget/chat/stream")
async def widget_chat_stream(
    payload: WidgetChatRequest,
    request: Request,
    credentials: BearerDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    llm_client: LLMClientDep,
) -> StreamingResponse:
    """Stream one public widget chat turn over SSE after auth, origin, and Valkey RL checks."""
    tenant, _bot_config = await _resolve_widget_tenant(
        request=request,
        credentials=credentials,
        global_session=global_session,
        settings=settings,
    )

    client_ip = request.client.host if request.client else "unknown"
    await enforce_valkey_rate_limit(
        request.app.state.valkey,
        scope_key=f"widget:{tenant.id}:{client_ip}",
        max_requests=settings.widget_rate_limit_requests,
        window_seconds=settings.widget_rate_limit_window_seconds,
    )

    inbound = InboundMessage(
        tenant_id=tenant.id,
        channel="widget",
        external_user_id=payload.external_user_id,
        text=payload.text,
        source_tag=payload.source_tag,
        conversation_id=payload.conversation_id,
    )
    turn = await process_inbound_message(
        inbound=inbound,
        session_factory=request.app.state.db_session_factory,
        settings=settings,
        http_client=request.app.state.http_client,
        embedder=embedder,
        llm_client=llm_client,
    )
    return StreamingResponse(
        stream_chat_turn(turn),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
