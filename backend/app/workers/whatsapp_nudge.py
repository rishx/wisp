"""Native Valkey worker: sends at most ONE 4-hour WhatsApp follow-up strictly inside Meta's 24h window."""

from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Conversation
from app.db.session import tenant_db_session
from app.services.workflows.suppression import is_contact_suppressed


async def run_whatsapp_in_window_nudges(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    now_utc: datetime | None = None,
) -> list[str]:
    """Identify eligible WhatsApp conversations (4h..23h old, nudge_sent_at IS NULL) and mark 1 nudge."""
    now = now_utc or datetime.now(UTC)
    min_age_cutoff = now - timedelta(hours=4)
    # 23h ceiling leaves a safe 1-hour buffer inside Meta's free 24-hour customer service window
    max_age_cutoff = now - timedelta(hours=23)
    nudged_conversation_ids: list[str] = []

    async with session_factory() as global_session:
        tenants = (
            (await global_session.execute(select(Tenant).where(Tenant.is_active.is_(True))))
            .scalars()
            .all()
        )

    for tenant in tenants:
        caps = (tenant.bot_config_json or {}).get("capabilities") or {}
        if not caps.get("whatsapp_nudge"):
            continue
        excluded = {c.strip().lower() for c in tenant.excluded_contacts}

        async with tenant_db_session(session_factory, tenant.id) as ts:
            candidates = (
                (
                    await ts.execute(
                        select(Conversation).where(
                            Conversation.channel == "whatsapp",
                            Conversation.status == "bot",
                            Conversation.stage.in_(["new", "qualifying"]),
                            Conversation.nudge_sent_at.is_(None),
                            Conversation.updated_at <= min_age_cutoff,
                            Conversation.updated_at >= max_age_cutoff,
                        )
                    )
                )
                .scalars()
                .all()
            )

            for conv in candidates:
                user_id = conv.external_user_id.strip().lower()
                if user_id in excluded:
                    continue
                async with session_factory() as sup_session:
                    if await is_contact_suppressed(sup_session, user_id):
                        continue
                # Mark atomically so at most ONE nudge is ever sent per conversation
                conv.nudge_sent_at = now
                nudged_conversation_ids.append(str(conv.id))

    return nudged_conversation_ids
