"""Unit and integration tests for Batch P4.4: Batched Embeddings + PostgreSQL Hybrid Search."""

import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete

from app.core.config import Settings, get_settings
from app.db.models.global_models import Tenant
from app.db.session import build_engine, build_session_factory
from app.services.ingestion.parsers import ParsedSection
from app.services.ingestion.pipeline import ingest_sections_for_tenant
from app.services.rag.embeddings import LiteLLMEmbeddingClient
from app.services.rag.retriever import search_tenant_chunks


class _OrthogonalEmbedder:
    """Returns orthogonal vectors so vector similarity alone is 0.0, proving FTS hybrid rescues it."""

    model_name = "test-hybrid-768"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            v = [0.0] * 768
            if "query" in t.lower() or "vaal" in t.lower():
                v[0] = 1.0
            else:
                v[1] = 1.0
            out.append(v)
        return out


async def test_embedding_client_batches_large_documents() -> None:
    """120 chunks must be split into 3 batches (50 + 50 + 20) to support huge docs cleanly."""
    seen_batch_sizes: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        batch = body["input"]
        seen_batch_sizes.append(len(batch))
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": [0.1] * 768} for i in range(len(batch))]},
        )

    cfg = Settings(app_env="local", database_user="aabe_app", embedding_batch_size=50)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        embedder = LiteLLMEmbeddingClient(settings=cfg, http_client=client)
        vecs = await embedder.embed_texts([f"chunk {i}" for i in range(120)])

    assert len(vecs) == 120
    assert seen_batch_sizes == [50, 50, 20]


@pytest.mark.integration
async def test_hybrid_search_finds_exact_rare_keyword_under_rls() -> None:
    """Live proof: Postgres FTS + pgvector RRF finds exact rare game/SKU terms inside tenant RLS."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P4.4 hybrid search test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    tenant_id = uuid4()
    suffix = uuid4().hex[:8]

    async with session_factory() as s:
        async with s.begin():
            s.add(Tenant(id=tenant_id, slug=f"hybrid-{suffix}", name="PoE2 Hybrid Test"))

    try:
        doc_text = (
            "Patch 1.0 Notes: The unique item Astramentis Amulet now grants +85 to all Attributes. "
            "Spark projectile speed increased by 12 percent."
        )

        # Force vector stored as [0, 1, 0...] while query vector is [1, 0, 0...] (cosine sim = 0.0)
        class _DocZeroSimEmbedder:
            model_name = "test-hybrid-doc-768"

            async def embed_texts(self, texts: list[str]) -> list[list[float]]:
                return [[0.0, 1.0] + [0.0] * 766 for _ in texts]

        await ingest_sections_for_tenant(
            session_factory,
            tenant_id=tenant_id,
            source_type="txt",
            title="poe2_patch_1_0.txt",
            source_uri="upload://poe2_patch_1_0.txt",
            raw_bytes=doc_text.encode("utf-8"),
            sections=[ParsedSection(text=doc_text, page=1)],
            embedder=_DocZeroSimEmbedder(),
        )

        # Query with orthogonal vector [1, 0, 0...] but exact rare term "Astramentis Amulet"
        hits = await search_tenant_chunks(
            session_factory,
            tenant_id=tenant_id,
            query_embedding=[1.0] + [0.0] * 767,
            query_text="Astramentis Amulet",
            top_k=5,
            use_hybrid=True,
        )
        assert len(hits) == 1
        assert "Astramentis Amulet" in hits[0].content
        assert hits[0].similarity >= 0.75
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(delete(Tenant).where(Tenant.id == tenant_id))
        await engine.dispose()
