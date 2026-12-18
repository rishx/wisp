"""Smoke tests for FastAPI config guardrails and health endpoints."""

import os

import httpx
import pytest
from pydantic import ValidationError

from app.api.v1 import health as health_module
from app.core.config import Settings
from app.main import create_app


def test_config_rejects_superuser_or_owner_role() -> None:
    """Runtime settings must refuse postgres and aabe_owner to prevent RLS bypass."""
    with pytest.raises(ValidationError):
        Settings(database_user="postgres")

    with pytest.raises(ValidationError):
        Settings(database_user="aabe_owner")


async def test_liveness_endpoint_returns_ok() -> None:
    """Liveness endpoint returns 200 without touching external services."""
    app = create_app(Settings(app_env="local", database_user="aabe_app"))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/health/live")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "Wisp"


async def test_readiness_all_healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Readiness returns 200 when Postgres, Valkey, and LiteLLM probes succeed."""

    async def _ok_pg(_settings: Settings) -> health_module.DependencyStatus:
        return health_module.DependencyStatus(status="ok")

    async def _ok_valkey(_valkey: object, _timeout: float) -> health_module.DependencyStatus:
        return health_module.DependencyStatus(status="ok")

    async def _ok_litellm(_client: object, _settings: Settings) -> health_module.DependencyStatus:
        return health_module.DependencyStatus(status="ok")

    monkeypatch.setattr(health_module, "check_postgres", _ok_pg)
    monkeypatch.setattr(health_module, "check_valkey", _ok_valkey)
    monkeypatch.setattr(health_module, "check_litellm", _ok_litellm)

    app = create_app(Settings(app_env="local", database_user="aabe_app"))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/health/ready")

    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


async def test_readiness_returns_503_when_dependency_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Readiness returns 503 degraded when any core dependency fails."""

    async def _ok_pg(_settings: Settings) -> health_module.DependencyStatus:
        return health_module.DependencyStatus(status="ok")

    async def _fail_valkey(_valkey: object, _timeout: float) -> health_module.DependencyStatus:
        return health_module.DependencyStatus(status="error", detail="ConnectionError")

    async def _ok_litellm(_client: object, _settings: Settings) -> health_module.DependencyStatus:
        return health_module.DependencyStatus(status="ok")

    monkeypatch.setattr(health_module, "check_postgres", _ok_pg)
    monkeypatch.setattr(health_module, "check_valkey", _fail_valkey)
    monkeypatch.setattr(health_module, "check_litellm", _ok_litellm)

    app = create_app(Settings(app_env="local", database_user="aabe_app"))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/health/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["checks"]["valkey"]["status"] == "error"


@pytest.mark.integration
async def test_live_docker_stack_readiness() -> None:
    """Hits live local Postgres + Valkey + LiteLLM when AABE_RUN_INTEGRATION=1."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live Docker stack test")

    app = create_app()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/v1/health/ready")

    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "ok"
