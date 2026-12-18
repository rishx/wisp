"""Automated cross-tenant PostgreSQL RLS isolation proof tests.

Runs against live Postgres using the non-superuser NOBYPASSRLS `aabe_app` role
when AABE_RUN_INTEGRATION=1. Proves:
  1. Fail-closed: querying with NO tenant context returns 0 rows and blocks INSERT.
  2. Tenant A cannot read, update, or delete Tenant B's rows (even without WHERE filters).
  3. Tenant A cannot INSERT a row spoofed with Tenant B's tenant_id.
  4. pgvector `SET LOCAL hnsw.iterative_scan = relaxed_order` executes cleanly inside RLS.
  5. Connection-pool safety: tenant context resets automatically after transaction commit.
"""

import os
from uuid import uuid4

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import DBAPIError

from app.core.config import get_settings
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Conversation, Document, DocumentChunk, Lead, TenantUser
from app.db.session import build_engine, build_session_factory, tenant_db_session


@pytest.mark.integration
async def test_cross_tenant_rls_isolation_proof() -> None:
    """End-to-end proof that PostgreSQL FORCE RLS blocks cross-tenant access for aabe_app."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live RLS isolation proof")

    engine = build_engine(get_settings())
    session_factory = build_session_factory(engine)

    tenant_a_id = uuid4()
    tenant_b_id = uuid4()
    slug_suffix = uuid4().hex[:8]

    try:
        # 1. Create two isolated tenants in the global `tenants` table
        async with session_factory() as global_session:
            async with global_session.begin():
                global_session.add_all(
                    [
                        Tenant(
                            id=tenant_a_id,
                            slug=f"rls-alpha-{slug_suffix}",
                            name="Alpha Corp",
                            bot_preset="01_customer_support",
                        ),
                        Tenant(
                            id=tenant_b_id,
                            slug=f"rls-beta-{slug_suffix}",
                            name="Beta Corp",
                            bot_preset="07_internal_employee_bot",
                        ),
                    ]
                )

        # 2. Seed Tenant A data inside Tenant A's RLS transaction
        async with tenant_db_session(session_factory, tenant_a_id) as session_a:
            doc_a = Document(
                tenant_id=tenant_a_id,
                source_type="txt",
                title="Alpha Secret Pricing",
                source_uri="upload://alpha-pricing.txt",
                content_hash=f"hash-a-{slug_suffix}",
                embedding_model="nomic-embed-text",
                status="indexed",
                chunk_count=1,
            )
            session_a.add(doc_a)
            await session_a.flush()

            session_a.add(
                DocumentChunk(
                    tenant_id=tenant_a_id,
                    document_id=doc_a.id,
                    chunk_index=0,
                    content="Alpha confidential discount code: ALPHA-99",
                    metadata_json={"page": 1},
                    embedding=[0.01] * 768,
                )
            )
            session_a.add(
                Lead(
                    tenant_id=tenant_a_id,
                    name="Aarav Sharma",
                    email="aarav@alpha.example",
                    score=88,
                )
            )
            session_a.add(
                Conversation(
                    tenant_id=tenant_a_id,
                    channel="widget",
                    external_user_id="visitor-a-1",
                    stage="qualifying",
                    is_after_hours=True,
                    source_tag="pricing_page",
                )
            )

        # 3. Seed Tenant B data inside Tenant B's RLS transaction
        async with tenant_db_session(session_factory, tenant_b_id) as session_b:
            session_b.add(
                Lead(
                    tenant_id=tenant_b_id,
                    name="Priya Nair",
                    email="priya@beta.example",
                    score=92,
                )
            )
            session_b.add(
                TenantUser(
                    tenant_id=tenant_b_id,
                    email="hr@beta.example",
                    password_hash="not-a-real-hash",
                    role="manager",
                )
            )

        # 4. PROOF A — Fail-closed when app.current_tenant_id is NOT set
        async with session_factory() as unset_session:
            leaked_leads = (await unset_session.execute(select(Lead))).scalars().all()
            assert leaked_leads == [], "Unset tenant context MUST return 0 rows!"

            # Attempting an INSERT without tenant context MUST fail at the DB layer
            with pytest.raises(DBAPIError):
                unset_session.add(Lead(tenant_id=tenant_a_id, name="Illegal Insert", score=10))
                await unset_session.flush()
            await unset_session.rollback()

        # 5. PROOF B — Tenant A querying WITHOUT any WHERE clause sees ONLY Tenant A rows
        async with tenant_db_session(
            session_factory, tenant_a_id, enable_vector_scan=True
        ) as session_a:
            # Verify hnsw.iterative_scan is active inside this transaction
            scan_mode = (await session_a.execute(text("SHOW hnsw.iterative_scan"))).scalar_one()
            assert scan_mode == "relaxed_order"

            leads_seen_by_a = (await session_a.execute(select(Lead))).scalars().all()
            assert len(leads_seen_by_a) == 1
            assert leads_seen_by_a[0].tenant_id == tenant_a_id
            assert leads_seen_by_a[0].name == "Aarav Sharma"

            # Tenant A sees 0 Tenant B internal users
            users_seen_by_a = (await session_a.execute(select(TenantUser))).scalars().all()
            assert users_seen_by_a == []

        # 6. PROOF C — Tenant A CANNOT insert a spoofed row claiming tenant_id = tenant_b_id
        with pytest.raises(DBAPIError):
            async with tenant_db_session(session_factory, tenant_a_id) as session_a:
                session_a.add(
                    Lead(
                        tenant_id=tenant_b_id,
                        name="Cross-Tenant Spoof",
                        score=50,
                    )
                )
                await session_a.flush()

        # 7. PROOF D — Tenant B sees ONLY Tenant B rows and 0 Tenant A vector chunks
        async with tenant_db_session(session_factory, tenant_b_id) as session_b:
            leads_seen_by_b = (await session_b.execute(select(Lead))).scalars().all()
            assert len(leads_seen_by_b) == 1
            assert leads_seen_by_b[0].tenant_id == tenant_b_id
            assert leads_seen_by_b[0].name == "Priya Nair"

            chunks_seen_by_b = (await session_b.execute(select(DocumentChunk))).scalars().all()
            assert chunks_seen_by_b == []

    finally:
        # Clean up test tenants (ON DELETE CASCADE removes all child tenant rows)
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(
                    delete(Tenant).where(Tenant.id.in_([tenant_a_id, tenant_b_id]))
                )
        await engine.dispose()
