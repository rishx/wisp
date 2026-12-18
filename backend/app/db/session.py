"""Connection-pool-safe async SQLAlchemy engine and tenant RLS session context."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings


def build_engine(settings: Settings | None = None) -> AsyncEngine:
    """Create the asyncpg SQLAlchemy engine bound to the non-superuser aabe_app role."""
    cfg = settings or get_settings()
    return create_async_engine(
        cfg.sqlalchemy_database_url,
        pool_size=cfg.database_pool_size,
        max_overflow=cfg.database_max_overflow,
        # pool_pre_ping prevents stale socket errors after Postgres restarts or idle timeouts
        pool_pre_ping=True,
        echo=False,
    )


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Build an async session factory with expire_on_commit=False for async safety."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )


async def get_db(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """Yield a global (non-tenant) DB session for operator/global tables.

    Note: Querying any RLS-protected table through this session returns 0 rows and
    blocks writes because app.current_tenant_id is intentionally unset (fail-closed).
    """
    async with session_factory() as session:
        yield session


@asynccontextmanager
async def tenant_db_session(
    session_factory: async_sessionmaker[AsyncSession],
    tenant_id: UUID,
    *,
    enable_vector_scan: bool = False,
) -> AsyncIterator[AsyncSession]:
    """Open a transaction-scoped RLS session bound strictly to one tenant_id.

    Uses PostgreSQL `set_config(..., true)` (equivalent to SET LOCAL) inside an explicit
    transaction so tenant context NEVER leaks across pooled connections.
    When `enable_vector_scan=True`, enables pgvector 0.8.0 `hnsw.iterative_scan` so
    RLS-filtered HNSW queries never under-return chunks for smaller tenants.
    """
    async with session_factory() as session:
        async with session.begin():
            await session.execute(
                text("SELECT set_config('app.current_tenant_id', :tenant_id, true)"),
                {"tenant_id": str(tenant_id)},
            )
            if enable_vector_scan:
                await session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            yield session
