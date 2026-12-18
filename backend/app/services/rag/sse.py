"""Server-Sent Events (SSE) helper for streaming verified agent steps and answer tokens."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from app.schemas.chat import ChatTurnResponse


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Format a single SSE frame with JSON payload."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_chat_turn(
    turn: ChatTurnResponse,
    *,
    chunk_words: int = 6,
    delay_seconds: float = 0.0,
) -> AsyncIterator[str]:
    """Stream verified agent_steps, answer text chunks, and final ChatTurnResponse JSON.

    Because Output Guard and PII redaction run before streaming begins, unverified or
    leaked tokens are never sent to the client.
    """
    for step in turn.agent_steps:
        yield format_sse_event("step", step)

    words = turn.answer.split(" ")
    for idx in range(0, len(words), max(1, chunk_words)):
        piece = " ".join(words[idx : idx + chunk_words])
        if idx + chunk_words < len(words):
            piece += " "
        yield format_sse_event("token", {"delta": piece})
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

    yield format_sse_event("done", turn.model_dump(mode="json"))
