"""Deterministic emergency kill-switch checks (global_chat_paused, global_outreach_paused)."""

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.global_models import SystemControl

VALID_CONTROL_KEYS: frozenset[str] = frozenset({"global_chat_paused", "global_outreach_paused"})


async def is_control_enabled(session: AsyncSession, key: str) -> bool:
    """Return True if the named emergency kill switch is currently enabled."""
    result = await session.execute(select(SystemControl.enabled).where(SystemControl.key == key))
    enabled = result.scalar_one_or_none()
    return bool(enabled)


async def assert_chat_not_paused(session: AsyncSession) -> None:
    """Fail fast with HTTP 503 whenever global_chat_paused is enabled by an admin."""
    if await is_control_enabled(session, "global_chat_paused"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat service is temporarily paused by system administrator.",
        )


async def assert_outreach_not_paused(session: AsyncSession) -> None:
    """Fail fast with HTTP 503 whenever global_outreach_paused is enabled by an admin."""
    if await is_control_enabled(session, "global_outreach_paused"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Outreach automation is temporarily paused by system administrator.",
        )
