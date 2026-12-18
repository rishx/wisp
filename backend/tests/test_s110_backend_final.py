"""Unit tests for Step 1.10: prompt heading_path + tool catalog, latency_ms, and benchmark."""

from uuid import uuid4

from app.schemas.chat import ChatTurnResponse
from app.schemas.presets import CapabilityFlags, TenantBotConfig
from app.services.rag.benchmark import format_benchmark_markdown, run_retrieval_benchmark
from app.services.rag.prompt_builder import build_rag_messages
from app.services.rag.retriever import RetrievedChunk


def test_prompt_builder_includes_heading_path_and_tool_catalog() -> None:
    cfg = TenantBotConfig(
        capabilities=CapabilityFlags(rag=True, agentic_tools=True),
        allowed_tools=["search_knowledge_base", "create_support_ticket"],
        max_tool_steps_per_turn=3,
    )
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="handbook.md",
        source_uri="upload://handbook.md",
        chunk_index=0,
        content="Refunds take 14 days.",
        metadata_json={"page": 2, "heading_path": "Policies > Refunds"},
        similarity=0.89,
    )
    msgs = build_rag_messages(
        tenant_name="Wisp Demo",
        bot_config=cfg,
        system_prompt_overrides=None,
        chunks=[chunk],
        user_message="How long do refunds take?",
        current_stage="new",
        history=[],
    )
    system_msg = msgs[0]["content"]
    user_msg = msgs[-1]["content"]
    assert "search_knowledge_base (read-only)" in system_msg
    assert "create_support_ticket (requires human approval)" in system_msg
    assert "Policies > Refunds | p.2" in user_msg


def test_benchmark_hybrid_reranker_beats_vector_only() -> None:
    metrics = run_retrieval_benchmark()
    by_mode = {m.mode: m for m in metrics}
    assert by_mode["Hybrid RRF + Reranker"].mrr >= by_mode["Vector-only"].mrr
    assert by_mode["Hybrid RRF + Reranker"].recall_at_1 == 1.0
    md = format_benchmark_markdown(metrics)
    assert "| Hybrid RRF + Reranker |" in md


def test_chat_turn_response_includes_latency_ms() -> None:
    resp = ChatTurnResponse(
        conversation_id=uuid4(),
        answer="OK",
        citations=[],
        confidence_score=0.9,
        stage="qualifying",
        status="bot",
        needs_human=False,
        is_after_hours=False,
        latency_ms=142,
    )
    assert resp.latency_ms == 142
