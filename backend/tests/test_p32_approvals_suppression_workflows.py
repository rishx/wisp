"""Unit and integration tests for Global Suppression List & Approval Queue."""

import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete

from app.core.config import get_settings
from app.core.security import create_operator_token, hash_password
from app.db.models.global_models import Operator, SuppressionEntry
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.services.workflows.suppression import normalize_contact


def test_normalize_contact_canonicalizes_email_and_phone() -> None:
    assert normalize_contact("  User@Example.COM ") == "user@example.com"
    assert normalize_contact("  +919876543210  ") == "+919876543210"


@pytest.mark.integration
async def test_suppression_list_crud_api() -> None:
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live suppression integration test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    target_email = f"optout-{suffix}@example.com"

    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=f"supp-admin-{suffix}@wisp-test.com",
                password_hash=hash_password("Str0ngPass-P32!"),
                role="admin",
                is_active=True,
            )
            s.add(op)
            await s.flush()
            op_id = op.id

    token, _ = create_operator_token(operator_id=op_id, role="admin", settings=settings)
    headers = {"Authorization": f"Bearer {token}"}

    try:
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                created = await client.post(
                    "/api/v1/suppression",
                    headers=headers,
                    json={
                        "email_or_phone": target_email,
                        "reason": "unsubscribe",
                        "jurisdiction": "IN_DPDP",
                    },
                )
                assert created.status_code == 201, created.text
                entry_id = created.json()["id"]

                listed = await client.get("/api/v1/suppression", headers=headers)
                assert listed.status_code == 200
                assert any(row["id"] == entry_id for row in listed.json())

                deleted = await client.delete(
                    f"/api/v1/suppression/{entry_id}",
                    headers=headers,
                )
                assert deleted.status_code == 204
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(
                    delete(SuppressionEntry).where(
                        SuppressionEntry.email_or_phone == target_email.lower()
                    )
                )
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
        await engine.dispose()
