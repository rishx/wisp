"""Lightweight, zero-bloat Langfuse v4 ingestion tracer (no-op when unconfigured)."""

import base64
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


async def emit_langfuse_trace(
    *,
    settings: Settings,
    http_client: httpx.AsyncClient,
    name: str,
    tenant_id: str,
    conversation_id: str,
    metadata: dict[str, Any],
) -> None:
    """Emit a non-blocking trace event to Langfuse v4 when LANGFUSE_* env vars are set."""
    host = settings.langfuse_host.strip().rstrip("/")
    pub = settings.langfuse_public_key.strip()
    sec = settings.langfuse_secret_key.get_secret_value().strip()
    if not (host and pub and sec):
        return

    auth = base64.b64encode(f"{pub}:{sec}".encode()).decode("ascii")
    now_iso = datetime.now(UTC).isoformat()
    payload = {
        "batch": [
            {
                "id": str(uuid4()),
                "timestamp": now_iso,
                "type": "trace-create",
                "body": {
                    "id": str(uuid4()),
                    "name": name,
                    "sessionId": conversation_id,
                    "userId": tenant_id,
                    "metadata": metadata,
                },
            }
        ]
    }
    try:
        await http_client.post(
            f"{host}/api/public/ingestion",
            headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
            json=payload,
            timeout=3.0,
        )
    except Exception as exc:
        # Tracing must never break live customer chat turns
        logger.warning("Langfuse trace skipped: %s", type(exc).__name__)
