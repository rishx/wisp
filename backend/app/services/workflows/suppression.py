"""Deterministic global opt-out / suppression list helpers (IN_DPDP / GDPR / CAN-SPAM)."""

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.global_models import SuppressionEntry
from app.schemas.approvals import Jurisdiction, SuppressionReason


def normalize_contact(contact: str) -> str:
    """Normalize email or phone to lowercase stripped form for deterministic matching."""
    return contact.strip().lower()


async def is_contact_suppressed(session: AsyncSession, contact: str) -> bool:
    """Return True if the normalized email/phone is on the global suppression list."""
    norm = normalize_contact(contact)
    found = (
        await session.execute(
            select(SuppressionEntry.id).where(SuppressionEntry.email_or_phone == norm)
        )
    ).scalar_one_or_none()
    return found is not None


async def assert_contact_not_suppressed(session: AsyncSession, contact: str) -> None:
    """Block outreach/demo queuing with HTTP 409 if the contact has opted out."""
    if await is_contact_suppressed(session, contact):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Contact '{normalize_contact(contact)}' is on the global suppression list.",
        )


async def add_to_suppression_list(
    session: AsyncSession,
    *,
    contact: str,
    reason: SuppressionReason,
    jurisdiction: Jurisdiction = "IN_DPDP",
) -> SuppressionEntry:
    """Idempotently add a normalized contact to the global suppression list."""
    norm = normalize_contact(contact)
    existing = (
        await session.execute(
            select(SuppressionEntry).where(SuppressionEntry.email_or_phone == norm)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    entry = SuppressionEntry(
        email_or_phone=norm,
        reason=reason,
        jurisdiction=jurisdiction,
    )
    session.add(entry)
    await session.flush()
    await session.refresh(entry)
    return entry
