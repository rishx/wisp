"""FastAPI application factory, security headers, CORS, static asset serving, and lifespan."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from redis.asyncio import Redis

from app.api.v1.analytics import router as analytics_router
from app.api.v1.approvals import router as approvals_router
from app.api.v1.auth import router as auth_router
from app.api.v1.billing import router as billing_router
from app.api.v1.chat import router as chat_router
from app.api.v1.documents import router as documents_router
from app.api.v1.health import router as health_router
from app.api.v1.internal_chat import router as internal_chat_router
from app.api.v1.system_controls import router as system_controls_router
from app.api.v1.tenants import router as tenants_router
from app.api.v1.tools import router as tools_router
from app.api.v1.webhooks import router as webhooks_router
from app.api.v1.whatsapp import router as whatsapp_router
from app.api.v1.widget import router as widget_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.db.session import build_engine, build_session_factory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WIDGET_DIST_DIR = _REPO_ROOT / "widget" / "dist"
_CONSOLE_DIST_DIR = _REPO_ROOT / "console" / "dist"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Initialize shared async pools once per worker process and close cleanly on shutdown.
        db_engine = build_engine(cfg)
        db_session_factory = build_session_factory(db_engine)
        valkey_client = Redis.from_url(
            cfg.valkey_url,
            decode_responses=True,
            socket_connect_timeout=cfg.healthcheck_timeout_seconds,
            socket_timeout=cfg.healthcheck_timeout_seconds,
        )
        # follow_redirects=False ensures outbound HTTP helpers never silently follow SSRF redirects.
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.healthcheck_timeout_seconds),
            follow_redirects=False,
        )
        app.state.db_engine = db_engine
        app.state.db_session_factory = db_session_factory
        app.state.valkey = valkey_client
        app.state.http_client = http_client
        try:
            yield
        finally:
            await http_client.aclose()
            await valkey_client.aclose()
            await db_engine.dispose()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        # Disable interactive OpenAPI/ReDoc in production to reduce surface exposure.
        docs_url="/docs" if cfg.app_env != "production" else None,
        redoc_url="/redoc" if cfg.app_env != "production" else None,
        lifespan=lifespan,
    )

    # Baseline HTTP security headers applied to every API and static Console response.
    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "DENY")
        return response

    # CORS origins come from CORS_ALLOW_ORIGINS; credentials stay disabled because
    # authentication uses explicit Bearer JWTs (never ambient cookies).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(auth_router, prefix="/api/v1")
    app.include_router(tenants_router, prefix="/api/v1")
    app.include_router(system_controls_router, prefix="/api/v1")
    app.include_router(documents_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(internal_chat_router, prefix="/api/v1")
    app.include_router(widget_router, prefix="/api/v1")
    app.include_router(approvals_router, prefix="/api/v1")
    app.include_router(webhooks_router, prefix="/api/v1")
    app.include_router(analytics_router, prefix="/api/v1")
    app.include_router(whatsapp_router, prefix="/api/v1")
    app.include_router(billing_router, prefix="/api/v1")
    app.include_router(tools_router, prefix="/api/v1")

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: cfg

    # Serve pre-built frontend bundles when present on disk.
    if _WIDGET_DIST_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_WIDGET_DIST_DIR)), name="widget-static")
    if _CONSOLE_DIST_DIR.exists():
        app.mount(
            "/console",
            StaticFiles(directory=str(_CONSOLE_DIST_DIR), html=True),
            name="operator-console",
        )


    return app


app = create_app()
