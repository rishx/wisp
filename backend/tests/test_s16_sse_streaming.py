"""Unit tests for Step 1.6: verified SSE streaming endpoints and frame formatting."""

from uuid import uuid4

import pytest

from app.api.v1.chat import router as chat_router
from app.api.v1.widget import router as widget_router
from app.schemas.chat import ChatTurnResponse
from app.services.rag.sse import format_sse_event, stream_chat_turn


def test_sse_routes_registered() -> None:
    chat_paths = {route.path for route in chat_router.routes}
    widget_paths = {route.path for route in widget_router.routes}
    assert "/tenants/{tenant_id}/chat/stream" in chat_paths
    assert "/widget/chat/stream" in widget_paths


@pytest.mark.asyncio
async def test_sse_streaming_emits_steps_tokens_and_done() -> None:
    turn = ChatTurnResponse(
        conversation_id=uuid4(),
        answer="Refunds are processed within 14 business days.",
        citations=["Policy"],
        confidence_score=0.91,
        stage="qualifying",
        status="bot",
        needs_human=False,
        is_after_hours=False,
        agent_steps=[{"step": "retrieve", "chunks_found": 2}],
        groundedness_score=0.95,
    )
    frame = format_sse_event("step", {"step": "retrieve"})
    assert frame.startswith("event: step\ndata: ")

    frames = [chunk async for chunk in stream_chat_turn(turn, chunk_words=3)]
    assert any(f.startswith("event: step\n") for f in frames)
    assert any(f.startswith("event: token\n") for f in frames)
    assert frames[-1].startswith("event: done\n")
    assert '"groundedness_score": 0.95' in frames[-1]
