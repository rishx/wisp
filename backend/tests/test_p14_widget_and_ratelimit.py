"""Unit and integration tests for Batch P1.4: widget tokens, domain allowlist & Valkey RL."""

import os
from uuid import uuid4

import httpx
import jwt
import pytest
from sqlalchemy import delete

from app.api.v1.chat import get_llm_client
from app.api.v1.documents import get_embedding_provider
from app.core.config import Settings, get_settings
from app.core.preset_loader import build_bot_config
from app.core.security import (
    create_operator_token,
    create_widget_token,
    decode_operator_token,
    decode_tenant_user_token,
    decode_widget_token,
    hash_password,
)
from app.db.models.global_models import Operator, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.schemas.chat import LLMChatOutput
from app.services.domain_guard import is_origin_allowed
from app.services.rag.llm_client import LLMCompletionResult


class _SimpleEmbedder:
    model_name = "test-p14-768"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * 767 for _ in texts]


class _SimpleLLM:
    async def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
    ) -> LLMCompletionResult:
        return LLMCompletionResult(
            output=LLMChatOutput(
                answer="We are open Mon-Sat 10am to 7:30pm.",
                citations=["hours.txt"],
                needs_human=False,
                next_stage="qualifying",
            ),
            token_usage={"prompt_tokens": 50, "completion_tokens": 20},
            model="mock-p14",
        )


def test_widget_token_scoping_and_domain_allowlist() -> None:
    """Widget JWTs decode strictly as widget tokens and domain guard blocks spoofed hosts."""
    cfg = Settings(app_env="local", database_user="aabe_app")
    tid = uuid4()
    token, ttl = create_widget_token(tenant_id=tid, settings=cfg)
    assert ttl > 0
    assert decode_widget_token(token, cfg) == tid

    # Widget token MUST fail operator and employee decoders
    with pytest.raises(jwt.PyJWTError):
        decode_operator_token(token, cfg)
    with pytest.raises(jwt.PyJWTError):
        decode_tenant_user_token(token, cfg)

    # Domain allowlist checks
    rules = ["clinic.example", "*.smilecare.in"]
    assert is_origin_allowed(
        allowed_domains=rules, origin_header="https://clinic.example", referer_header=None
    )
    assert is_origin_allowed(
        allowed_domains=rules, origin_header="https://book.smilecare.in", referer_header=None
    )
    # Suffix spoofing must be blocked
    assert not is_origin_allowed(
        allowed_domains=rules, origin_header="https://evil-smilecare.in", referer_header=None
    )
    # Missing Origin/Referer must be blocked when allowlist is set
    assert not is_origin_allowed(allowed_domains=rules, origin_header=None, referer_header=None)


@pytest.mark.integration
async def test_widget_domain_guard_internal_block_and_valkey_rate_limit() -> None:
    """Live proof: widget config/chat enforce domain allowlist, block Bot #7, and enforce 429 RL."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P1.4 integration test")

    base_settings = get_settings()
    # Use tight rate limit (2 reqs / 60s) for deterministic 429 verification
    settings = base_settings.model_copy(update={"widget_rate_limit_requests": 2})
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    pub_tenant_id = uuid4()
    int_tenant_id = uuid4()

    _, pub_cfg = build_bot_config("01_customer_support")
    _, int_cfg = build_bot_config("07_internal_employee_bot")

    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=f"widget-admin-{suffix}@aabe-test.com",
                password_hash=hash_password("Str0ngPass-P14!"),
                role="admin",
                is_active=True,
            )
            s.add(op)
            s.add_all(
                [
                    Tenant(
                        id=pub_tenant_id,
                        slug=f"pub-{suffix}",
                        name="SmileCare Clinic",
                        bot_preset="01_customer_support",
                        bot_config_json=pub_cfg,
                        allowed_domains=["smilecare.example"],
                        branding_json={"primary_color": "#0ea5e9", "greeting": "Namaste!"},
                    ),
                    Tenant(
                        id=int_tenant_id,
                        slug=f"int-{suffix}",
                        name="Private HR Bot",
                        bot_preset="07_internal_employee_bot",
                        bot_config_json=int_cfg,
                    ),
                ]
            )
            await s.flush()
            op_id = op.id

    op_token, _ = create_operator_token(operator_id=op_id, role="admin", settings=settings)
    op_headers = {"Authorization": f"Bearer {op_token}"}

    try:
        app = create_app(settings)
        app.dependency_overrides[get_embedding_provider] = lambda: _SimpleEmbedder()
        app.dependency_overrides[get_llm_client] = lambda: _SimpleLLM()

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Mint widget tokens for public and internal tenants
                tok_pub = await client.post(
                    f"/api/v1/tenants/{pub_tenant_id}/widget-token", headers=op_headers
                )
                assert tok_pub.status_code == 200, tok_pub.text
                widget_token = tok_pub.json()["widget_token"]
                assert "widget.iife.js" in tok_pub.json()["embed_snippet"]

                tok_int = await client.post(
                    f"/api/v1/tenants/{int_tenant_id}/widget-token", headers=op_headers
                )
                int_widget_token = tok_int.json()["widget_token"]

                # 2. Disallowed Origin MUST receive 403
                bad_origin = await client.get(
                    "/api/v1/widget/config",
                    headers={
                        "Authorization": f"Bearer {widget_token}",
                        "Origin": "https://evil.example",
                    },
                )
                assert bad_origin.status_code == 403

                # 3. Internal-auth tenant (Bot #7) MUST be blocked on public widget endpoint (403)
                blocked_internal = await client.get(
                    "/api/v1/widget/config",
                    headers={"Authorization": f"Bearer {int_widget_token}"},
                )
                assert blocked_internal.status_code == 403

                # 4. Allowed Origin gets branding config cleanly
                ok_headers = {
                    "Authorization": f"Bearer {widget_token}",
                    "Origin": "https://smilecare.example",
                }
                cfg_resp = await client.get("/api/v1/widget/config", headers=ok_headers)
                assert cfg_resp.status_code == 200
                assert cfg_resp.json()["branding_json"]["greeting"] == "Namaste!"

                # 5. Valkey rate limit: 2 requests pass, 3rd returns 429 with Retry-After
                for _ in range(2):
                    r = await client.post(
                        "/api/v1/widget/chat",
                        headers=ok_headers,
                        json={"text": "Hello", "external_user_id": "visitor-1"},
                    )
                    assert r.status_code == 200, r.text

                r3 = await client.post(
                    "/api/v1/widget/chat",
                    headers=ok_headers,
                    json={"text": "Third message", "external_user_id": "visitor-1"},
                )
                assert r3.status_code == 429
                assert int(r3.headers["retry-after"]) >= 1
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(
                    delete(Tenant).where(Tenant.id.in_([pub_tenant_id, int_tenant_id]))
                )
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
        await engine.dispose()
