"""Live integration proof for Step 7: LLM -> Allowlisted Tool -> Final Grounded Chat Reply."""

import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete

from app.api.v1.chat import get_llm_client
from app.api.v1.documents import get_embedding_provider
from app.core.config import get_settings
from app.core.preset_loader import build_bot_config
from app.core.security import create_operator_token, hash_password
from app.db.models.global_models import Operator, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.schemas.chat import LLMChatOutput, RequestedToolCall
from app.services.rag.llm_client import LLMCompletionResult


class _ZeroChunkEmbedder:
    model_name = "test-v11-768"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


class _TwoStepToolMockLLM:
    """Turn 1 proposes generate_quote_draft; Turn 2 reads tool result and writes final answer."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete_structured(
        self,
        *,
        messages: list[dict[str, str]],
        virtual_key: str | None = None,
    ) -> LLMCompletionResult:
        self.calls += 1
        if self.calls == 1:
            return LLMCompletionResult(
                output=LLMChatOutput(
                    answer="Calculating your quote...",
                    requested_tool=RequestedToolCall(
                        tool_name="generate_quote_draft",
                        arguments={
                            "customer_name": "Kiran",
                            "plan_name": "Retainer Pro",
                            "quantity": 2,
                            "unit_price_usd": "300",
                            "discount_pct": "10",
                        },
                    ),
                ),
                token_usage={},
                model="mock-v11",
            )
        assert "<tool_result>" in messages[-1]["content"]
        assert "540.00" in messages[-1]["content"]
        return LLMCompletionResult(
            output=LLMChatOutput(
                answer="Your quote for 2x Retainer Pro (10% off) is $540.00.",
                citations=[],
                requested_tool=None,
            ),
            token_usage={},
            model="mock-v11",
        )


@pytest.mark.integration
async def test_live_chat_auto_executes_allowlisted_tool_and_replies() -> None:
    """Proves Step 7: chat turn executes allowlisted tool mid-turn & feeds result back to LLM."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live v1.1 tool-loop test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    tenant_id = uuid4()
    _, cfg9 = build_bot_config("09_agentic_automation")

    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=f"v11-admin-{suffix}@aabe-test.com",
                password_hash=hash_password("Str0ngPass-V11!"),
                role="admin",
                is_active=True,
            )
            s.add(op)
            s.add(
                Tenant(
                    id=tenant_id,
                    slug=f"agent-loop-{suffix}",
                    name="Agentic Loop Co",
                    bot_preset="09_agentic_automation",
                    bot_config_json=cfg9,
                )
            )
            await s.flush()
            op_id = op.id

    token, _ = create_operator_token(operator_id=op_id, role="admin", settings=settings)
    headers = {"Authorization": f"Bearer {token}"}
    mock_llm = _TwoStepToolMockLLM()

    try:
        app = create_app(settings)
        app.dependency_overrides[get_embedding_provider] = lambda: _ZeroChunkEmbedder()
        app.dependency_overrides[get_llm_client] = lambda: mock_llm

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    f"/api/v1/tenants/{tenant_id}/chat/test",
                    headers=headers,
                    json={"text": "Quote me 2 Retainer Pro plans at $300 with 10% discount"},
                )
                assert resp.status_code == 200, resp.text
                body = resp.json()
                assert mock_llm.calls == 2
                assert "$540.00" in body["answer"]
                assert len(body["tool_calls"]) == 1
                assert body["tool_calls"][0]["tool_name"] == "generate_quote_draft"
                assert body["tool_calls"][0]["status"] == "executed"
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(delete(Tenant).where(Tenant.id == tenant_id))
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
        await engine.dispose()
