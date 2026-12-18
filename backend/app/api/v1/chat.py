"""Operator test-chat and SSE streaming endpoints for verifying any tenant end-to-end."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.api.deps import CurrentOperatorDep, SettingsDep
from app.api.v1.documents import EmbedderDep
from app.schemas.chat import ChatTestRequest, ChatTurnResponse, InboundMessage
from app.services.rag.engine import process_inbound_message
from app.services.rag.llm_client import ChatCompletionProvider, LiteLLMChatClient
from app.services.rag.redteam import RedTeamReport, run_workspace_redteam
from app.services.rag.sse import stream_chat_turn

router = APIRouter(prefix="/tenants/{tenant_id}/chat", tags=["chat"])


def get_llm_client(request: Request, settings: SettingsDep) -> ChatCompletionProvider:
    """Build default LiteLLM chat client (overridable cleanly in pytest)."""
    return LiteLLMChatClient(settings=settings, http_client=request.app.state.http_client)


LLMClientDep = Annotated[ChatCompletionProvider, Depends(get_llm_client)]


@router.post("/test", response_model=ChatTurnResponse)
async def test_tenant_chat(
    tenant_id: UUID,
    payload: ChatTestRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    llm_client: LLMClientDep,
) -> ChatTurnResponse:
    """Send a test turn into the unified Agentic RAG engine as an authenticated operator."""
    inbound = InboundMessage(
        tenant_id=tenant_id,
        channel=payload.channel,
        external_user_id=payload.external_user_id,
        text=payload.text,
        source_tag=payload.source_tag,
        conversation_id=payload.conversation_id,
        deep_read=payload.deep_read,
    )
    return await process_inbound_message(
        inbound=inbound,
        session_factory=request.app.state.db_session_factory,
        settings=settings,
        http_client=request.app.state.http_client,
        embedder=embedder,
        llm_client=llm_client,
    )


@router.post("/stream")
async def stream_tenant_chat(
    tenant_id: UUID,
    payload: ChatTestRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    llm_client: LLMClientDep,
) -> StreamingResponse:
    """Stream verified agent_steps, answer tokens, and final ChatTurnResponse over SSE."""
    inbound = InboundMessage(
        tenant_id=tenant_id,
        channel=payload.channel,
        external_user_id=payload.external_user_id,
        text=payload.text,
        source_tag=payload.source_tag,
        conversation_id=payload.conversation_id,
        deep_read=payload.deep_read,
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


@router.post("/redteam", response_model=RedTeamReport)
async def redteam_tenant_workspace(
    tenant_id: UUID,
    request: Request,
    _operator: CurrentOperatorDep,
    embedder: EmbedderDep,
) -> RedTeamReport:
    """Run pre-launch prompt-injection, PII-masking, and live retrieval readiness checks."""
    return await run_workspace_redteam(
        tenant_id=tenant_id,
        session_factory=request.app.state.db_session_factory,
        embedder=embedder,
    )
