"""Unit tests for v1.4 contextual follow-up enrichment, query embedding cache, and OR FTS."""

import json

import httpx

from app.core.config import Settings
from app.services.rag.embeddings import LiteLLMEmbeddingClient
from app.services.rag.engine import build_contextual_search_query
from app.services.rag.retriever import _build_fts_or_query


def test_contextual_followup_query_enrichment() -> None:
    """Short pronoun follow-ups inherit prior user topic; standalone queries stay untouched."""
    history = [
        ("user", "Tell me about the Shadow class in 1.0.0"),
        ("assistant", "The Shadow uses daggers and traps."),
    ]
    enriched = build_contextual_search_query("What are his ascendancies?", history)
    assert "Shadow class" in enriched
    assert "ascendancies" in enriched

    standalone = build_contextual_search_query(
        "What are the pricing tiers and annual billing discounts for enterprise plans?",
        history,
    )
    assert standalone.startswith("What are the pricing tiers")
    assert "Shadow" not in standalone


async def test_embedding_client_caches_single_queries() -> None:
    """Repeated single-query lookups hit the in-memory TTL cache without extra HTTP calls."""
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.25] * 768} for _ in body["input"]]},
        )

    cfg = Settings(app_env="local", database_user="aabe_app")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        embedder = LiteLLMEmbeddingClient(
            settings=cfg,
            http_client=client,
            inter_batch_delay_seconds=0.0,
        )
        v1 = await embedder.embed_texts(["What is the clinic timing?"])
        v2 = await embedder.embed_texts(["  what is the clinic timing?  "])

    assert calls == 1
    assert v1 == v2


def test_fts_or_query_strips_stop_words() -> None:
    """Natural-language questions compile into stop-word-free OR prefix tsquery."""
    q = _build_fts_or_query("What new classes and ascendancies are added in 1.0.0?")
    assert q is not None
    assert "what" not in q
    assert "classes:*" in q
    assert "ascendancies:*" in q
    assert " | " in q
