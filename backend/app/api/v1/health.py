"""Liveness and readiness endpoints for FastAPI, Postgres, Valkey, and LiteLLM."""

import asyncio
import logging
from typing import Annotated, Literal

import asyncpg
import httpx
from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel
from redis.asyncio import Redis

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/health", tags=["health"])
SettingsDep = Annotated[Settings, Depends(get_settings)]


class DependencyStatus(BaseModel):
    """Health result for a single infrastructure dependency."""

    status: Literal["ok", "error"]
    detail: str | None = None


class LivenessResponse(BaseModel):
    """Process liveness payload (no external I/O)."""

    status: Literal["ok"]
    service: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    """Aggregated readiness payload across all core local/prod dependencies."""

    status: Literal["ok", "degraded"]
    checks: dict[str, DependencyStatus]


async def check_postgres(settings: Settings) -> DependencyStatus:
    """Verify Postgres connectivity as the aabe_app role within the configured timeout."""
    conn: asyncpg.Connection | None = None
    try:
        conn = await asyncpg.connect(
            dsn=settings.postgres_asyncpg_dsn,
            timeout=settings.healthcheck_timeout_seconds,
        )
        result = await conn.fetchval("SELECT 1")
        if result == 1:
            return DependencyStatus(status="ok")
        return DependencyStatus(status="error", detail="Unexpected SELECT 1 response")
    except Exception as exc:
        # Log class name only to avoid leaking DSN credentials into responses/logs
        logger.warning("Postgres readiness check failed: %s", type(exc).__name__)
        return DependencyStatus(status="error", detail=type(exc).__name__)
    finally:
        if conn is not None:
            await conn.close()


async def check_valkey(valkey: Redis, timeout: float) -> DependencyStatus:
    """Verify Valkey connectivity via PING."""
    try:
        pong = await asyncio.wait_for(valkey.ping(), timeout=timeout)
        if pong:
            return DependencyStatus(status="ok")
        return DependencyStatus(status="error", detail="PING returned falsy")
    except Exception as exc:
        logger.warning("Valkey readiness check failed: %s", type(exc).__name__)
        return DependencyStatus(status="error", detail=type(exc).__name__)


async def check_litellm(
    http_client: httpx.AsyncClient,
    settings: Settings,
) -> DependencyStatus:
    """Verify LiteLLM Proxy liveliness endpoint (no master key needed)."""
    url = f"{settings.litellm_base_url.rstrip('/')}/health/liveliness"
    try:
        resp = await http_client.get(url, timeout=settings.healthcheck_timeout_seconds)
        if resp.status_code == 200:
            return DependencyStatus(status="ok")
        return DependencyStatus(status="error", detail=f"HTTP {resp.status_code}")
    except Exception as exc:
        logger.warning("LiteLLM readiness check failed: %s", type(exc).__name__)
        return DependencyStatus(status="error", detail=type(exc).__name__)


@router.get("/live", response_model=LivenessResponse)
async def liveness(settings: SettingsDep) -> LivenessResponse:
    """Fast process liveness check; never touches external dependencies."""
    return LivenessResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
    )


@router.get("/ready", response_model=ReadinessResponse)
async def readiness(
    request: Request,
    response: Response,
    settings: SettingsDep,
) -> ReadinessResponse:
    """Check Postgres, Valkey, and LiteLLM concurrently; return 503 if any check fails."""
    valkey: Redis = request.app.state.valkey
    http_client: httpx.AsyncClient = request.app.state.http_client

    pg_status, valkey_status, litellm_status = await asyncio.gather(
        check_postgres(settings),
        check_valkey(valkey, settings.healthcheck_timeout_seconds),
        check_litellm(http_client, settings),
    )

    checks = {
        "postgres": pg_status,
        "valkey": valkey_status,
        "litellm": litellm_status,
    }
    all_ok = all(item.status == "ok" for item in checks.values())

    if not all_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ok" if all_ok else "degraded",
        checks=checks,
    )
