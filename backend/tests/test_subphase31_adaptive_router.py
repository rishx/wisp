"""Sub-Phase 3.1 unit tests: upfront adaptive query router & lean fast_rag prompting."""

from uuid import uuid4

from app.schemas.presets import TenantBotConfig
from app.services.rag.engine import decompose_compound_query, is_broad_overview_query
from app.services.rag.prompt_builder import build_rag_messages
from app.services.rag.retriever import RetrievedChunk
from app.services.rag.router import classify_query_route


def _route(
    query: str,
    *,
    allowed_tools: list[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    decision = classify_query_route(
        query=query,
        raw_user_text=query,
        allowed_tools=allowed_tools or [],
        is_broad_overview=is_broad_overview_query(query),
        compound_sub_queries=decompose_compound_query(query),
    )
    return decision.route, decision.reasons


def test_simple_single_fact_routes_to_fast_rag() -> None:
    route, reasons = _route(
        "What is the return policy window?",
        allowed_tools=["search_knowledge_base", "crm_lookup_contact", "create_crm_deal"],
    )
    assert route == "fast_rag"
    assert reasons == ("simple_single_fact",)


def test_comparative_query_routes_to_agentic_loop() -> None:
    route, reasons = _route(
        "Compare the Starter plan vs Pro plan pricing limits",
        allowed_tools=["search_knowledge_base"],
    )
    assert route == "agentic_loop"
    assert "comparative_query" in reasons


def test_compound_multi_hop_query_routes_to_agentic_loop() -> None:
    route, reasons = _route(
        "What is our refund policy? And how many days do enterprise accounts get?",
        allowed_tools=["search_knowledge_base"],
    )
    assert route == "agentic_loop"
    assert "multi_hop_compound" in reasons


def test_broad_overview_query_routes_to_agentic_loop() -> None:
    route, reasons = _route(
        "Summarize all major changes in the Q4 release notes",
        allowed_tools=["search_knowledge_base"],
    )
    assert route == "agentic_loop"
    assert "broad_overview" in reasons


def test_crm_and_quote_intents_require_matching_allowlisted_tools() -> None:
    # Without CRM/action tools enabled, email/quote text stays on fast_rag
    route_no_tools, _ = _route(
        "Look up contact alice@acme.com and open deals",
        allowed_tools=["search_knowledge_base"],
    )
    assert route_no_tools == "fast_rag"

    # With crm_lookup_contact enabled, routes to agentic_loop
    route_crm, reasons_crm = _route(
        "Look up contact alice@acme.com and open deals",
        allowed_tools=["search_knowledge_base", "crm_lookup_contact"],
    )
    assert route_crm == "agentic_loop"
    assert "crm_or_action_intent" in reasons_crm

    # Quote intent routes to agentic_loop when generate_quote_draft is allowlisted
    route_quote, reasons_quote = _route(
        "Quote me 2 Retainer Pro plans at $300 with 10% discount",
        allowed_tools=["generate_quote_draft"],
    )
    assert route_quote == "agentic_loop"
    assert "crm_or_action_intent" in reasons_quote


def test_live_url_routes_to_agentic_loop_only_when_fetch_tool_allowed() -> None:
    query = "Check https://example.com/pricing for the latest plan details"
    route_off, _ = _route(query, allowed_tools=["search_knowledge_base"])
    assert route_off == "fast_rag"

    route_on, reasons_on = _route(query, allowed_tools=["fetch_public_webpage"])
    assert route_on == "agentic_loop"
    assert "live_url_grounding" in reasons_on


def test_fast_rag_prompt_omits_tool_catalog_to_save_tokens() -> None:
    cfg = TenantBotConfig(
        system_instructions="Answer concisely.",
        allowed_tools=["search_knowledge_base", "crm_lookup_contact", "create_crm_deal"],
    )
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="FAQ",
        source_uri="upload://faq.md",
        chunk_index=0,
        content="Returns are accepted within 30 days.",
        metadata_json={},
        similarity=0.91,
    )
    full_msgs = build_rag_messages(
        tenant_name="Acme",
        bot_config=cfg,
        system_prompt_overrides=None,
        chunks=[chunk],
        user_message="What is the return window?",
        current_stage="new",
        history=[],
        include_tools=True,
    )
    fast_msgs = build_rag_messages(
        tenant_name="Acme",
        bot_config=cfg,
        system_prompt_overrides=None,
        chunks=[chunk],
        user_message="What is the return window?",
        current_stage="new",
        history=[],
        include_tools=False,
    )
    assert "crm_lookup_contact" in full_msgs[0]["content"]
    assert "crm_lookup_contact" not in fast_msgs[0]["content"]
    assert len(fast_msgs[0]["content"]) < len(full_msgs[0]["content"])
