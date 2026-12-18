"""Telegram Bot API hot-lead & system alert notifier (safe no-op when unconfigured)."""

import logging
from typing import Any

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


async def send_telegram_alert(
    *,
    settings: Settings,
    http_client: httpx.AsyncClient,
    title: str,
    details: dict[str, Any],
) -> bool:
    """Send a concise plain-text alert to the workspace operator Telegram chat."""
    token = settings.telegram_bot_token.get_secret_value().strip()
    chat_id = settings.telegram_chat_id.strip()
    if not (token and chat_id):
        return False

    # Prefix outbound operator alerts with the Wisp product name
    lines = [f"[Wisp] {title}"]
    for key, val in details.items():
        if val is not None and str(val).strip():
            lines.append(f"- {key}: {val}")
    text = "\n".join(lines)

    try:
        resp = await http_client.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=5.0,
        )
        return resp.status_code == 200
    except Exception as exc:
        logger.warning("Telegram alert skipped: %s", type(exc).__name__)
        return False
