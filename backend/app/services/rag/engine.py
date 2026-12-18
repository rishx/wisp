"""Core RAG orchestration loop: retrieval, tool execution, and guardrails."""

import asyncio
import json
import re
import time
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.crypto import decrypt_secret
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Conversation, Lead, Message
from app.db.session import tenant_db_session
from app.schemas.chat import (
    ChatTurnResponse,
    ConversationStage,
    EvidenceChunk,
    InboundMessage,
)
from app.schemas.presets import TenantBotConfig
from app.services.kill_switch import assert_chat_not_paused
from app.services.rag.business_hours import is_after_hours
from app.services.rag.corrective import MAX_CORRECTIVE_RAG_RETRIES, grade_pass1_retrieval
from app.services.rag.embeddings import EmbeddingProvider
from app.services.rag.evaluator import compute_groundedness_score
from app.services.rag.guardrails import (
    SAFE_INPUT_REFUSAL,
    log_guardrail_event,
    screen_llm_output,
    screen_user_input,
)
from app.services.rag.llm_client import (
    BudgetExceededError,
    ChatCompletionProvider,
    LLMCompletionResult,
    MalformedLLMOutputError,
)
from app.services.rag.map_reduce import run_map_reduce_synthesis
from app.services.rag.prompt_builder import build_rag_messages
from app.services.rag.reranker import rerank_chunks
from app.services.rag.retriever import (
    RetrievedChunk,
    fetch_all_document_chunks,
    list_tenant_section_headings,
    search_stratified_document_chunks,
    search_tenant_chunks,
)
from app.services.rag.router import classify_query_route
from app.services.rag.stage_machine import compute_next_stage, score_captured_lead
from app.services.rag.tracing import emit_langfuse_trace
from app.services.rag.trajectory import TurnTrajectoryTracker, attach_trajectory_to_usage
from app.services.tools.registry import (
    HARD_MAX_TOOL_STEPS,
    ToolPermissionError,
    ToolStepLimitError,
    execute_allowlisted_tool,
)

MAX_CORRECTIVE_RETRIES = 1
_FOLLOWUP_CUES = frozenset(
    {
        "it", "its", "they", "them", "their", "he", "his", "she", "her",
        "this", "that", "these", "those", "more", "details", "explain",
        "else", "also", "elaborate", "how", "why",
    }
)
_REWRITE_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does",
        "for", "from", "have", "hello", "hey", "hi", "how", "i", "in", "is", "it",
        "me", "my", "of", "on", "or", "our", "please", "tell", "the", "to", "us",
        "we", "what", "when", "where", "which", "who", "why", "with", "would", "you", "your",
    }
)


def build_contextual_search_query(user_text: str, history: list[tuple[str, str]]) -> str:
    """Enrich short pronoun follow-ups with the prior user turn so RAG keeps topic context."""
    words = re.findall(r"[A-Za-z0-9]+", user_text.lower())
    if not history or len(words) > 12 or not any(w in _FOLLOWUP_CUES for w in words):
        return user_text
    prev_user = next((msg for role, msg in reversed(history) if role == "user"), "")
    if not prev_user:
        return user_text
    return f"{prev_user[:240]} {user_text}"[:500]


def rewrite_low_evidence_query(query: str) -> str:
    """Distill a noisy natural-language query into crisp domain keywords for 1-step re-retrieval."""
    tokens = re.findall(r"[A-Za-z0-9_-]{2,}", query.lower())
    keywords: list[str] = []
    for tok in tokens:
        if tok not in _REWRITE_STOPWORDS and tok not in keywords:
            keywords.append(tok)
    rewritten = " ".join(keywords[:12]).strip()
    return rewritten if rewritten and rewritten != query.strip().lower() else ""

_COMPOUND_SPLIT_RE = re.compile(
    r"(?:\?\s+|\b(?:and also|as well as|plus tell me|also what|also how)\b)",
    re.IGNORECASE,
)

# Split comparative queries ("compare X vs Y", "difference between X and Y") into entity sub-queries
_COMPARE_PAIR_RE = re.compile(
    r"(?:compare|contrast|difference(?:s)?\s+between)\s+(.+?)\s+(?:vs\.?|versus|and|with)\s+(.+)",
    re.IGNORECASE,
)


def decompose_compound_query(query: str, *, max_sub_queries: int = 3) -> list[str]:
    """Split compound or comparative questions into 2-3 focused sub-queries."""
    cleaned = query.strip()
    if len(cleaned) < 24:
        return [cleaned]

    parts = [p.strip(" ?.;,") for p in _COMPOUND_SPLIT_RE.split(cleaned) if p.strip(" ?.;,")]
    meaningful = [p for p in parts if len(p.split()) >= 3]
    if len(meaningful) >= 2:
        return meaningful[:max_sub_queries]

    comp_match = _COMPARE_PAIR_RE.search(cleaned)
    if comp_match:
        left = comp_match.group(1).strip(" ?.;,")
        right = comp_match.group(2).strip(" ?.;,")
        if left and right and left.lower() != right.lower():
            return [cleaned, left, right][:max_sub_queries]

    return [cleaned]


BROAD_QUERY_MIN_TOP_K = 16
BROAD_QUERY_DIVERSITY_LAMBDA = 0.62

_BROAD_QUERY_RE = re.compile(
    r"\b("
    r"summarize|summary|overview|highlights|breakdown|recap|"
    r"all\s+(?:the\s+)?(?:changes|updates|buffs|nerfs|items|features|rules|policies)|"
    r"what(?:'s|\s+is|\s+are|\s+was|\s+were)\s+"
    r"(?:new|changed|buffed|nerfed|updated|missed)|"
    r"buffs?\s+and\s+nerfs?|buffed\s+and\s+nerfed|nerfs?\s+and\s+buffs?|"
    r"major\s+changes|biggest\s+changes|key\s+changes|patch\s+notes|full\s+list|"
    r"everything\s+(?:that|about|in)|compare\s+all"
    r")\b",
    re.IGNORECASE,
)


_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)


def is_broad_overview_query(query: str) -> bool:
    """Detect global/multi-section overview queries that need wider document coverage."""
    return bool(_BROAD_QUERY_RE.search(query.strip()))


def plan_broad_sub_queries(
    query: str,
    section_headings: list[str],
    *,
    max_sections: int = 4,
) -> list[str]:
    """Build section-targeted fan-out queries for broad overview questions."""
    base = query.strip()
    planned = [base]
    seen_lower: set[str] = {base.lower()}
    for heading in section_headings[:max_sections]:
        clean_h = heading.strip()
        if not clean_h:
            continue
        candidate = f"{base} — {clean_h}"
        if candidate.lower() not in seen_lower:
            seen_lower.add(candidate.lower())
            planned.append(candidate)
    return planned


def _merge_broad_coverage_chunks(
    query: str,
    primary: list[RetrievedChunk],
    band_groups: list[list[RetrievedChunk]],
    *,
    limit: int,
    diversity_lambda: float = BROAD_QUERY_DIVERSITY_LAMBDA,
) -> list[RetrievedChunk]:
    """Combine primary chunks with stratified band anchors and MMR-diverse fill.

    - Preserves slot 0 as the single highest-relevance chunk (protects Recall@1 / MRR).
    - Guarantees top-1 anchor coverage from every positional document band so no section
      of a large document (e.g. Core Systems, Skills, Uniques, Bug Fixes) is starved.
    - Fills remaining slots with MMR-reranked candidates across the full merged pool.
    """
    by_id: dict[UUID, RetrievedChunk] = {}
    for chunk in primary:
        existing = by_id.get(chunk.chunk_id)
        if existing is None or chunk.similarity > existing.similarity:
            by_id[chunk.chunk_id] = chunk
    for group in band_groups:
        for chunk in group:
            existing = by_id.get(chunk.chunk_id)
            if existing is None or chunk.similarity > existing.similarity:
                by_id[chunk.chunk_id] = chunk

    if not by_id or limit <= 0:
        return []

    selected: list[RetrievedChunk] = []
    seen_ids: set[UUID] = set()

    # Slot 0: preserve top primary relevance anchor
    if primary:
        top_chunk = by_id[primary[0].chunk_id]
        selected.append(top_chunk)
        seen_ids.add(top_chunk.chunk_id)

    # Guarantee 1 anchor chunk per positional band
    for group in band_groups:
        for chunk in group:
            if len(selected) >= limit:
                break
            if chunk.chunk_id not in seen_ids:
                selected.append(by_id[chunk.chunk_id])
                seen_ids.add(chunk.chunk_id)
                break

    remaining_slots = limit - len(selected)
    if remaining_slots > 0:
        remaining_pool = [c for cid, c in by_id.items() if cid not in seen_ids]
        if remaining_pool:
            reranked = rerank_chunks(
                query,
                remaining_pool,
                top_k=remaining_slots,
                diversity_lambda=diversity_lambda,
            )
            selected.extend(reranked)

    return selected[:limit]



def _merge_unique_chunks(
    primary: list[RetrievedChunk],
    secondary: list[RetrievedChunk],
    *,
    limit: int,
) -> list[RetrievedChunk]:
    """Merge chunks by chunk_id keeping the highest calibrated similarity."""
    by_id: dict[UUID, RetrievedChunk] = {}
    for chunk in primary + secondary:
        existing = by_id.get(chunk.chunk_id)
        if existing is None or chunk.similarity > existing.similarity:
            by_id[chunk.chunk_id] = chunk
    merged = sorted(by_id.values(), key=lambda c: c.similarity, reverse=True)
    return merged[:limit]

def build_evidence_payload(
    chunks: list[RetrievedChunk],
    *,
    max_items: int = 6,
    max_excerpt_chars: int = 500,
) -> list[EvidenceChunk]:
    """Serialize top retrieved chunks for click-to-verify citation highlighting in the UI."""
    items: list[EvidenceChunk] = []
    for chunk in chunks[:max_items]:
        page_raw = chunk.metadata_json.get("page")
        page = int(page_raw) if isinstance(page_raw, int) else None
        heading_raw = chunk.metadata_json.get("heading_path")
        heading_path = str(heading_raw) if heading_raw else None
        items.append(
            EvidenceChunk(
                document_title=chunk.document_title,
                source_uri=chunk.source_uri,
                page=page,
                heading_path=heading_path,
                similarity=round(float(chunk.similarity), 4),
                excerpt=chunk.content[:max_excerpt_chars],
            )
        )
    return items



async def _complete_with_corrective_retry(
    *,
    llm_client: ChatCompletionProvider,
    messages: list[dict[str, str]],
    virtual_key: str | None,
    chunks: list[RetrievedChunk],
    had_tool_calls: bool,
) -> tuple[LLMCompletionResult | None, list[str]]:
    """Call LLM and run bounded 1-retry corrective loop on malformed JSON or Output Guard fail."""
    last_violations: list[str] = []

    for attempt in range(MAX_CORRECTIVE_RETRIES + 1):
        try:
            completion = await llm_client.complete_structured(
                messages=messages,
                virtual_key=virtual_key,
            )
        except MalformedLLMOutputError as exc:
            last_violations = ["malformed_json_output"]
            if attempt >= MAX_CORRECTIVE_RETRIES:
                return None, last_violations
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response was not valid JSON matching the required schema "
                        f"({exc}). Return ONLY a valid JSON object with keys: answer, citations, "
                        "needs_human, next_stage, captured_lead, requested_tool."
                    ),
                }
            )
            continue

        # Tool calls are executed before final answer screening
        if completion.output.requested_tool is not None:
            return completion, []

        guard = screen_llm_output(
            completion.output,
            chunks=chunks,
            had_tool_calls=had_tool_calls,
        )
        if guard.passed:
            return completion, []

        last_violations = guard.violations
        if attempt >= MAX_CORRECTIVE_RETRIES:
            return None, last_violations

        messages.append(
            {
                "role": "assistant",
                "content": completion.output.model_dump_json(),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Corrective fix required: {guard.corrective_instruction} "
                    "Return ONLY the corrected JSON object."
                ),
            }
        )

    return None, last_violations


async def process_inbound_message(
    *,
    inbound: InboundMessage,
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    http_client: httpx.AsyncClient,
    embedder: EmbeddingProvider,
    llm_client: ChatCompletionProvider,
) -> ChatTurnResponse:
    turn_started = time.perf_counter()
    async with session_factory() as global_session:
        await assert_chat_not_paused(global_session)
        tenant = (
            await global_session.execute(select(Tenant).where(Tenant.id == inbound.tenant_id))
        ).scalar_one_or_none()

    if tenant is None or not tenant.is_active:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active tenant not found.",
        )
    if tenant.expires_at is not None and tenant.expires_at <= datetime.now(UTC):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="This demo tenant has expired.",
        )

    bot_config = TenantBotConfig.model_validate(tenant.bot_config_json)
    after_hours_flag = is_after_hours(tenant.business_hours_json)
    agent_steps: list[dict[str, Any]] = []

    # Screen input before touching the database or model
    input_guard = screen_user_input(inbound.text)
    safe_user_text = input_guard.sanitized_text
    agent_steps.append(
        {
            "step": "input_guard",
            "status": "blocked" if input_guard.blocked else "passed",
            "redacted_pii": input_guard.redacted_types,
        }
    )

    async with tenant_db_session(session_factory, tenant.id) as session:
        conv: Conversation | None = None
        if inbound.conversation_id is not None:
            conv = (
                await session.execute(
                    select(Conversation).where(Conversation.id == inbound.conversation_id)
                )
            ).scalar_one_or_none()

        if conv is None:
            conv = Conversation(
                tenant_id=tenant.id,
                channel=inbound.channel,
                external_user_id=inbound.external_user_id,
                stage="new",
                status="bot",
                source_tag=inbound.source_tag,
                is_after_hours=after_hours_flag,
            )
            session.add(conv)
            await session.flush()

        hist_rows = (
            await session.execute(
                select(Message.role, Message.content)
                .where(Message.conversation_id == conv.id)
                .where(Message.role.in_(["user", "assistant"]))
                .order_by(Message.created_at.desc())
                .limit(6)
            )
        ).all()
        history = [(r.role, r.content) for r in reversed(hist_rows)]

        session.add(
            Message(
                tenant_id=tenant.id,
                conversation_id=conv.id,
                role="user",
                content=safe_user_text,
            )
        )
        conversation_id = conv.id
        current_stage: ConversationStage = conv.stage  # type: ignore[assignment]

        if input_guard.redacted_types:
            log_guardrail_event(
                tenant_id=str(tenant.id),
                conversation_id=str(conversation_id),
                phase="input_pii_redaction",
                action="masked",
                violations=input_guard.redacted_types,
            )

        if input_guard.blocked:
            session.add(
                Message(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    role="system",
                    content=(
                        f"GUARDRAIL_INPUT_BLOCK: violations={','.join(input_guard.violations)}"
                    ),
                )
            )
            session.add(
                Message(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=SAFE_INPUT_REFUSAL,
                    confidence_score=0.0,
                )
            )

    if input_guard.blocked:
        log_guardrail_event(
            tenant_id=str(tenant.id),
            conversation_id=str(conversation_id),
            phase="input_guard",
            action="blocked",
            violations=input_guard.violations,
        )
        await emit_langfuse_trace(
            settings=settings,
            http_client=http_client,
            name="chat_turn_input_guard_blocked",
            tenant_id=str(tenant.id),
            conversation_id=str(conversation_id),
            metadata={"violations": input_guard.violations, "blocked": True},
        )
        return ChatTurnResponse(
            conversation_id=conversation_id,
            answer=SAFE_INPUT_REFUSAL,
            citations=[],
            confidence_score=0.0,
            stage=current_stage,
            status="bot",
            needs_human=False,
            is_after_hours=after_hours_flag,
            guardrail_triggered=True,
            agent_steps=agent_steps,
            groundedness_score=0.0,
        )

    # Full-document map-reduce path when Deep Read is enabled
    if inbound.deep_read:
        all_chunks = await fetch_all_document_chunks(
            session_factory,
            tenant_id=tenant.id,
            max_chunks=300,
        )
        if all_chunks:
            agent_steps.append(
                {
                    "step": "deep_read_load",
                    "chunks_loaded": len(all_chunks),
                }
            )
            virtual_key = (
                decrypt_secret(tenant.litellm_virtual_key_encrypted, settings)
                if tenant.litellm_virtual_key_encrypted
                else None
            )
            try:
                mr = await run_map_reduce_synthesis(
                    tenant_name=tenant.name,
                    bot_config=bot_config,
                    system_prompt_overrides=tenant.system_prompt_overrides,
                    chunks=all_chunks,
                    user_query=safe_user_text,
                    current_stage=current_stage,
                    llm_client=llm_client,
                    virtual_key=virtual_key,
                )
            except BudgetExceededError:
                async with tenant_db_session(session_factory, tenant.id) as session:
                    session.add(
                        Message(
                            tenant_id=tenant.id,
                            conversation_id=conversation_id,
                            role="assistant",
                            content=bot_config.fallback_message,
                            confidence_score=1.0,
                        )
                    )
                return ChatTurnResponse(
                    conversation_id=conversation_id,
                    answer=bot_config.fallback_message,
                    citations=[],
                    confidence_score=1.0,
                    stage=current_stage,
                    status="bot",
                    needs_human=False,
                    is_after_hours=after_hours_flag,
                    budget_fallback=True,
                    agent_steps=agent_steps,
                    groundedness_score=0.0,
                    latency_ms=int((time.perf_counter() - turn_started) * 1000),
                )

            llm_out = mr.completion.output
            groundedness = compute_groundedness_score(llm_out.answer, all_chunks)
            agent_steps.append(
                {
                    "step": "map_batches",
                    "batches_total": mr.batches_total,
                    "batches_with_hits": mr.batches_with_hits,
                }
            )
            agent_steps.append(
                {
                    "step": "reduce_synthesize",
                    "status": "completed",
                    "citations_count": len(llm_out.citations),
                    "groundedness_score": groundedness,
                }
            )
            next_stage = compute_next_stage(
                current_stage=current_stage,
                proposed_stage=llm_out.next_stage,
                needs_human=llm_out.needs_human,
            )
            next_status = "escalated" if llm_out.needs_human else "bot"
            async with tenant_db_session(session_factory, tenant.id) as session:
                conv = (
                    await session.execute(
                        select(Conversation).where(Conversation.id == conversation_id)
                    )
                ).scalar_one()
                conv.stage = next_stage
                conv.status = next_status
                session.add(
                    Message(
                        tenant_id=tenant.id,
                        conversation_id=conversation_id,
                        role="assistant",
                        content=llm_out.answer,
                        citations_json=[{"title": c} for c in llm_out.citations],
                        confidence_score=1.0,
                        token_usage_json=mr.total_token_usage,
                    )
                )
            return ChatTurnResponse(
                conversation_id=conversation_id,
                answer=llm_out.answer,
                citations=llm_out.citations,
                confidence_score=1.0,
                stage=next_stage,
                status=next_status,
                needs_human=llm_out.needs_human,
                is_after_hours=after_hours_flag,
                agent_steps=agent_steps,
                groundedness_score=groundedness,
                evidence=build_evidence_payload(mr.evidence_chunks, max_items=12),
                latency_ms=int((time.perf_counter() - turn_started) * 1000),
            )

    # Upfront adaptive routing: fast 1-pass Hybrid RRF + MMR vs. bounded agentic loop
    search_query = build_contextual_search_query(safe_user_text, history)
    raw_broad = is_broad_overview_query(search_query)
    raw_sub_queries = decompose_compound_query(search_query)
    route_decision = classify_query_route(
        query=search_query,
        raw_user_text=safe_user_text,
        allowed_tools=list(bot_config.allowed_tools),
        is_broad_overview=raw_broad,
        compound_sub_queries=raw_sub_queries,
    )
    trajectory = TurnTrajectoryTracker(
        route=route_decision.route,
        route_reasons=list(route_decision.reasons),
        started_at=turn_started,
    )
    agent_steps.append(
        {
            "step": "route_query",
            "route": route_decision.route,
            "reasons": list(route_decision.reasons),
        }
    )
    retrieve_started = time.perf_counter()

    broad_query = route_decision.is_broad_overview
    effective_top_k = (
        max(bot_config.retrieval_top_k, BROAD_QUERY_MIN_TOP_K)
        if broad_query
        else bot_config.retrieval_top_k
    )
    diversity_lambda = BROAD_QUERY_DIVERSITY_LAMBDA if broad_query else 0.78

    # Simple single-fact queries stay on a single query pass; complex queries fan out
    sub_queries = (
        [search_query]
        if route_decision.route == "fast_rag"
        else list(route_decision.sub_queries)
    )
    section_headings: list[str] = []
    if len(sub_queries) > 1:
        agent_steps.append({"step": "plan_decompose", "sub_queries": sub_queries})
    elif broad_query:
        section_headings = await list_tenant_section_headings(
            session_factory,
            tenant_id=tenant.id,
            limit=4,
        )
        sub_queries = plan_broad_sub_queries(
            search_query,
            section_headings,
            max_sections=4,
        )

    query_vecs = await embedder.embed_texts(sub_queries)
    # Run sub-query retrieval concurrently (each call opens its own RLS-scoped session)
    search_results = await asyncio.gather(
        *(
            search_tenant_chunks(
                session_factory,
                tenant_id=tenant.id,
                query_embedding=q_vec,
                query_text=sub_q,
                top_k=effective_top_k,
                use_hybrid=bot_config.hybrid_search,
                diversity_lambda=diversity_lambda,
            )
            for sub_q, q_vec in zip(sub_queries, query_vecs, strict=True)
        )
    )
    raw_pool: list[RetrievedChunk] = [chunk for batch in search_results for chunk in batch]

    if broad_query and raw_pool:
        chunks = _merge_unique_chunks(raw_pool, [], limit=effective_top_k * 2)
        band_groups = await search_stratified_document_chunks(
            session_factory,
            tenant_id=tenant.id,
            document_id=chunks[0].document_id,
            query_embedding=query_vecs[0],
            bands=4,
            per_band=3,
        )
        chunks = _merge_broad_coverage_chunks(
            search_query,
            chunks,
            band_groups,
            limit=effective_top_k,
            diversity_lambda=diversity_lambda,
        )
        agent_steps.append(
            {
                "step": "plan_broad_coverage",
                "effective_top_k": effective_top_k,
                "sections_targeted": section_headings,
                "stratified_bands": len(band_groups),
            }
        )
    else:
        chunks = _merge_unique_chunks(raw_pool, [], limit=effective_top_k)

    top_similarity = chunks[0].similarity if chunks else 0.0
    retrieve_ms = trajectory.record_step(
        "retrieve",
        started_at=retrieve_started,
        meta={"chunks_found": len(chunks), "top_similarity": round(top_similarity, 4)},
    )
    agent_steps.append(
        {
            "step": "retrieve",
            "queries": sub_queries,
            "chunks_found": len(chunks),
            "top_similarity": round(top_similarity, 4),
            "latency_ms": retrieve_ms,
        }
    )

    # Grade Pass 1 retrieval confidence and run at most 1 corrective pass (wider top_k + rewrite)
    pass1_grade = grade_pass1_retrieval(
        query=search_query,
        chunks=chunks,
        confidence_threshold=tenant.confidence_threshold,
    )
    corrective_retries = 0
    if not pass1_grade.is_confident and corrective_retries < MAX_CORRECTIVE_RAG_RETRIES:
        corrective_started = time.perf_counter()
        rewritten_query = rewrite_low_evidence_query(search_query) or search_query
        retry_top_k = min(max(effective_top_k * 2, 10), 20)
        retry_vec = (await embedder.embed_texts([rewritten_query]))[0]
        retry_chunks = await search_tenant_chunks(
            session_factory,
            tenant_id=tenant.id,
            query_embedding=retry_vec,
            query_text=rewritten_query,
            top_k=retry_top_k,
            use_hybrid=bot_config.hybrid_search,
            diversity_lambda=diversity_lambda,
        )
        chunks = _merge_unique_chunks(chunks, retry_chunks, limit=retry_top_k)
        top_similarity = chunks[0].similarity if chunks else 0.0
        corrective_retries += 1
        trajectory.corrective_retries = corrective_retries
        corrective_ms = trajectory.record_step(
            "corrective_rag_retry",
            started_at=corrective_started,
            meta={"reason": pass1_grade.reason, "chunks_found": len(chunks)},
        )
        agent_steps.append(
            {
                "step": "corrective_rag_retry",
                "retry_count": corrective_retries,
                "reason": pass1_grade.reason,
                "keyword_coverage": round(pass1_grade.keyword_coverage, 3),
                "rewritten_query": rewritten_query,
                "wider_top_k": retry_top_k,
                "chunks_found": len(chunks),
                "top_similarity": round(top_similarity, 4),
                "latency_ms": corrective_ms,
            }
        )

    can_use_tools = bool(bot_config.allowed_tools)

    # Pre-fetch pasted URLs directly when fetch_public_webpage is enabled
    if "fetch_public_webpage" in bot_config.allowed_tools:
        url_match = _URL_IN_TEXT_RE.search(safe_user_text)
        if url_match:
            target_url = url_match.group(0).rstrip(".,;:")
            async with session_factory() as url_tool_session:
                try:
                    url_outcome = await execute_allowlisted_tool(
                        tenant=tenant,
                        tool_name="fetch_public_webpage",
                        raw_arguments={"url": target_url},
                        step_index=0,
                        global_session=url_tool_session,
                        settings=settings,
                        http_client=http_client,
                        session_factory=session_factory,
                        embedder=embedder,
                    )
                    if url_outcome.retrieved_chunks:
                        chunks = _merge_unique_chunks(
                            url_outcome.retrieved_chunks,
                            chunks,
                            limit=max(effective_top_k, len(chunks) + 1),
                        )
                        top_similarity = chunks[0].similarity if chunks else top_similarity
                    agent_steps.append(
                        {
                            "step": "tool_call",
                            "tool_name": "fetch_public_webpage",
                            "status": url_outcome.status,
                            "chunks_added": len(url_outcome.retrieved_chunks),
                            "step_index": 0,
                        }
                    )
                except (ToolPermissionError, ToolStepLimitError, ValidationError) as exc:
                    agent_steps.append(
                        {
                            "step": "tool_call",
                            "tool_name": "fetch_public_webpage",
                            "status": "blocked",
                            "error": str(exc),
                            "step_index": 0,
                        }
                    )

    # Skip the LLM if evidence is below threshold and no tools can help
    if (not chunks or top_similarity < tenant.confidence_threshold) and not can_use_tools:
        agent_steps.append(
            {
                "step": "confidence_gate",
                "status": "escalated",
                "threshold": tenant.confidence_threshold,
                "top_similarity": round(top_similarity, 4),
            }
        )
        next_stage = compute_next_stage(
            current_stage=current_stage,
            proposed_stage="escalated",
            needs_human=True,
        )
        async with tenant_db_session(session_factory, tenant.id) as session:
            conv = (
                await session.execute(
                    select(Conversation).where(Conversation.id == conversation_id)
                )
            ).scalar_one()
            conv.stage = next_stage
            conv.status = "escalated"
            session.add(
                Message(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=bot_config.fallback_message,
                    confidence_score=top_similarity,
                )
            )

        await emit_langfuse_trace(
            settings=settings,
            http_client=http_client,
            name="chat_turn_low_confidence_gate",
            tenant_id=str(tenant.id),
            conversation_id=str(conversation_id),
            metadata={"top_similarity": top_similarity, "gated": True},
        )
        return ChatTurnResponse(
            conversation_id=conversation_id,
            answer=bot_config.fallback_message,
            citations=[],
            confidence_score=top_similarity,
            stage=next_stage,
            status="escalated",
            needs_human=True,
            is_after_hours=after_hours_flag,
            agent_steps=agent_steps,
            groundedness_score=0.0,
        )

    # Keep fast_rag single-fact turns lean when Pass 1 retrieval is confident;
    # escalate to tools only on agentic_loop turns or when fast_rag recall is weak.
    enable_turn_tools = can_use_tools and (
        route_decision.route == "agentic_loop"
        or not chunks
        or top_similarity < tenant.confidence_threshold
    )
    messages = build_rag_messages(
        tenant_name=tenant.name,
        bot_config=bot_config,
        system_prompt_overrides=tenant.system_prompt_overrides,
        chunks=chunks,
        user_message=safe_user_text,
        current_stage=current_stage,
        history=history,
        include_tools=enable_turn_tools,
    )

    virtual_key = (
        decrypt_secret(tenant.litellm_virtual_key_encrypted, settings)
        if tenant.litellm_virtual_key_encrypted
        else None
    )

    executed_tools: list[dict[str, Any]] = []
    max_steps = (
        min(max(bot_config.max_tool_steps_per_turn, 3), HARD_MAX_TOOL_STEPS)
        if enable_turn_tools
        else 0
    )
    output_violations: list[str] = []

    synth_started = time.perf_counter()
    try:
        completion, output_violations = await _complete_with_corrective_retry(
            llm_client=llm_client,
            messages=messages,
            virtual_key=virtual_key,
            chunks=chunks,
            had_tool_calls=False,
        )

        # Allowlisted tool loop (capped at HARD_MAX_TOOL_STEPS)
        step = 0
        while (
            completion is not None
            and completion.output.requested_tool is not None
            and step < max_steps
        ):
            req_tool = completion.output.requested_tool
            tool_started = time.perf_counter()
            async with session_factory() as tool_session:
                try:
                    outcome = await execute_allowlisted_tool(
                        tenant=tenant,
                        tool_name=req_tool.tool_name,
                        raw_arguments=req_tool.arguments,
                        step_index=step,
                        global_session=tool_session,
                        settings=settings,
                        http_client=http_client,
                        session_factory=session_factory,
                        embedder=embedder,
                    )
                    chunks_added = 0
                    if outcome.retrieved_chunks:
                        before_ids = {c.chunk_id for c in chunks}
                        chunks = _merge_unique_chunks(
                            chunks,
                            outcome.retrieved_chunks,
                            limit=max(bot_config.retrieval_top_k, len(chunks) + 3),
                        )
                        chunks_added = len({c.chunk_id for c in chunks} - before_ids)
                        top_similarity = chunks[0].similarity if chunks else top_similarity
                    tool_record: dict[str, Any] = {
                        "tool_name": outcome.tool_name,
                        "status": outcome.status,
                        "result": outcome.result,
                        "approval_item_id": (
                            str(outcome.approval_item_id) if outcome.approval_item_id else None
                        ),
                    }
                except (ToolPermissionError, ToolStepLimitError, ValidationError) as exc:
                    chunks_added = 0
                    tool_record = {
                        "tool_name": req_tool.tool_name,
                        "status": "blocked",
                        "error": str(exc),
                    }

            tool_ms = trajectory.record_step(
                f"tool:{req_tool.tool_name}",
                started_at=tool_started,
                meta={"status": tool_record["status"], "step_index": step + 1},
            )
            trajectory.tool_step_count += 1
            tool_record["latency_ms"] = tool_ms
            executed_tools.append(tool_record)
            step_entry: dict[str, Any] = {
                "step": "tool_call",
                "tool_name": req_tool.tool_name,
                "status": tool_record["status"],
                "step_index": step + 1,
                "latency_ms": tool_ms,
            }
            if chunks_added:
                step_entry["chunks_added"] = chunks_added
            agent_steps.append(step_entry)
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"requested_tool": req_tool.model_dump(mode="json")}),
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"<tool_result>\n{json.dumps(tool_record)}\n</tool_result>\n"
                        "Now provide the final grounded JSON response to the user with "
                        "requested_tool set to null."
                    ),
                }
            )
            step += 1
            completion, output_violations = await _complete_with_corrective_retry(
                llm_client=llm_client,
                messages=messages,
                virtual_key=virtual_key,
                chunks=chunks,
                had_tool_calls=True,
            )
    except BudgetExceededError:
        agent_steps.append({"step": "budget_guard", "status": "fallback"})
        next_stage = compute_next_stage(
            current_stage=current_stage,
            proposed_stage="escalated",
            needs_human=True,
        )
        async with tenant_db_session(session_factory, tenant.id) as session:
            conv = (
                await session.execute(
                    select(Conversation).where(Conversation.id == conversation_id)
                )
            ).scalar_one()
            conv.stage = next_stage
            conv.status = "escalated"
            session.add(
                Message(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=bot_config.fallback_message,
                    confidence_score=top_similarity,
                )
            )
        return ChatTurnResponse(
            conversation_id=conversation_id,
            answer=bot_config.fallback_message,
            citations=[],
            confidence_score=top_similarity,
            stage=next_stage,
            status="escalated",
            needs_human=True,
            is_after_hours=after_hours_flag,
            budget_fallback=True,
            agent_steps=agent_steps,
            groundedness_score=0.0,
        )

    # Fall back safely if output validation still fails after retry
    if completion is None:
        agent_steps.append(
            {
                "step": "output_guard",
                "status": "safe_refusal",
                "violations": output_violations,
            }
        )
        next_stage = compute_next_stage(
            current_stage=current_stage,
            proposed_stage="escalated",
            needs_human=True,
        )
        async with tenant_db_session(session_factory, tenant.id) as session:
            conv = (
                await session.execute(
                    select(Conversation).where(Conversation.id == conversation_id)
                )
            ).scalar_one()
            conv.stage = next_stage
            conv.status = "escalated"
            session.add(
                Message(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    role="system",
                    content=(
                        f"GUARDRAIL_OUTPUT_REFUSAL: violations={','.join(output_violations)}"
                    ),
                )
            )
            session.add(
                Message(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    role="assistant",
                    content=bot_config.fallback_message,
                    confidence_score=top_similarity,
                )
            )

        log_guardrail_event(
            tenant_id=str(tenant.id),
            conversation_id=str(conversation_id),
            phase="output_guard",
            action="safe_refusal",
            violations=output_violations,
        )
        await emit_langfuse_trace(
            settings=settings,
            http_client=http_client,
            name="chat_turn_output_guard_refusal",
            tenant_id=str(tenant.id),
            conversation_id=str(conversation_id),
            metadata={"violations": output_violations, "safe_refusal": True},
        )
        return ChatTurnResponse(
            conversation_id=conversation_id,
            answer=bot_config.fallback_message,
            citations=[],
            confidence_score=top_similarity,
            stage=next_stage,
            status="escalated",
            needs_human=True,
            is_after_hours=after_hours_flag,
            tool_calls=executed_tools,
            guardrail_triggered=True,
            agent_steps=agent_steps,
            groundedness_score=0.0,
        )

    llm_out = completion.output
    groundedness = compute_groundedness_score(llm_out.answer, chunks) if chunks else None
    synth_ms = trajectory.record_step(
        "synthesize",
        started_at=synth_started,
        meta={"citations_count": len(llm_out.citations)},
    )
    trajectory_payload = trajectory.to_payload()
    persisted_usage = attach_trajectory_to_usage(completion.token_usage, trajectory_payload)
    agent_steps.append(
        {
            "step": "synthesize",
            "status": "completed",
            "citations_count": len(llm_out.citations),
            "groundedness_score": groundedness,
            "latency_ms": synth_ms,
        }
    )

    next_stage = compute_next_stage(
        current_stage=current_stage,
        proposed_stage=llm_out.next_stage,
        needs_human=llm_out.needs_human,
    )
    next_status = "escalated" if llm_out.needs_human else "bot"
    lead_id: UUID | None = None

    async with tenant_db_session(session_factory, tenant.id) as session:
        conv = (
            await session.execute(select(Conversation).where(Conversation.id == conversation_id))
        ).scalar_one()
        conv.stage = next_stage
        conv.status = next_status

        session.add(
            Message(
                tenant_id=tenant.id,
                conversation_id=conversation_id,
                role="assistant",
                content=llm_out.answer,
                citations_json=[{"title": c} for c in llm_out.citations],
                tool_calls_json=executed_tools or None,
                confidence_score=top_similarity,
                token_usage_json=persisted_usage,
            )
        )

        if bot_config.capabilities.lead_capture and llm_out.captured_lead is not None:
            lead_data = llm_out.captured_lead
            if any([lead_data.name, lead_data.email, lead_data.phone, lead_data.need]):
                lead = Lead(
                    tenant_id=tenant.id,
                    conversation_id=conversation_id,
                    name=lead_data.name,
                    email=lead_data.email,
                    phone=lead_data.phone,
                    source_tag=inbound.source_tag or conv.source_tag,
                    qualification_json=lead_data.model_dump(exclude_none=True),
                    score=score_captured_lead(lead_data),
                    status="new",
                )
                session.add(lead)
                await session.flush()
                lead_id = lead.id

    await emit_langfuse_trace(
        settings=settings,
        http_client=http_client,
        name="chat_turn_completed",
        tenant_id=str(tenant.id),
        conversation_id=str(conversation_id),
        metadata={
            "model": completion.model,
            "top_similarity": top_similarity,
            "groundedness_score": groundedness,
            "stage": next_stage,
            "needs_human": llm_out.needs_human,
            "tools_used": [t["tool_name"] for t in executed_tools],
            "usage": completion.token_usage,
            "trajectory": trajectory_payload,
        },
    )

    return ChatTurnResponse(
        conversation_id=conversation_id,
        answer=llm_out.answer,
        citations=llm_out.citations,
        confidence_score=top_similarity,
        stage=next_stage,
        status=next_status,
        needs_human=llm_out.needs_human,
        is_after_hours=after_hours_flag,
        lead_id=lead_id,
        tool_calls=executed_tools,
        agent_steps=agent_steps,
        groundedness_score=groundedness,
        evidence=build_evidence_payload(chunks, max_items=12 if broad_query else 6),
        latency_ms=int((time.perf_counter() - turn_started) * 1000),
    )
