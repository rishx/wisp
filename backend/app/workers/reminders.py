"""Native Valkey sorted-set appointment reminder scheduler and dispatcher (MIT, zero n8n)."""

from datetime import UTC, datetime, timedelta

import httpx
from redis.asyncio import Redis

from app.core.config import Settings
from app.schemas.integrations import DueReminderPayload
from app.services.integrations.telegram import send_telegram_alert

REMINDERS_ZSET_KEY = "aabe:reminders:due"


async def schedule_appointment_reminder(
    *,
    valkey: Redis,
    payload: DueReminderPayload,
    minutes_before: int = 60,
) -> float:
    """Enqueue an appointment reminder in Valkey sorted set keyed by UTC Unix timestamp."""
    due_at = payload.start_time.astimezone(UTC) - timedelta(minutes=minutes_before)
    score = due_at.timestamp()
    await valkey.zadd(REMINDERS_ZSET_KEY, {payload.model_dump_json(): score})
    return score


async def process_due_reminders(
    *,
    valkey: Redis,
    settings: Settings,
    http_client: httpx.AsyncClient,
    now_utc: datetime | None = None,
) -> int:
    """Pop all due reminders (score <= now) and dispatch notifications."""
    now_ts = (now_utc or datetime.now(UTC)).timestamp()
    due_items = await valkey.zrangebyscore(REMINDERS_ZSET_KEY, min="-inf", max=now_ts)
    if not due_items:
        return 0

    processed = 0
    for raw in due_items:
        # Remove first via ZREM to guarantee at-most-once dispatch across workers
        removed = await valkey.zrem(REMINDERS_ZSET_KEY, raw)
        if not removed:
            continue
        item = DueReminderPayload.model_validate_json(raw)
        await send_telegram_alert(
            settings=settings,
            http_client=http_client,
            title=f"Upcoming Appointment Reminder — {item.tenant_name}",
            details={
                "Attendee": item.attendee_name,
                "Email": item.attendee_email,
                "Starts At (UTC)": item.start_time.isoformat(),
            },
        )
        processed += 1
    return processed
