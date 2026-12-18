"""Hybrid pgvector + PostgreSQL full-text search with RRF and stratified sampling."""

import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models.tenant_models import Document, DocumentChunk
from app.db.session import tenant_db_session
from app.services.rag.reranker import rerank_chunks

_RRF_K = 60
_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "has", "have", "how", "i", "in", "is", "it", "me", "my",
        "of", "on", "or", "our", "please", "tell", "that", "the", "this", "to",
        "was", "we", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "you", "your",
    }
)
_FTS_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _build_fts_or_query(query_text: str) -> str | None:
    """Compile a natural-language question into a stop-word-free OR prefix tsquery."""
    tokens: list[str] = []
    for raw in _FTS_TOKEN_RE.findall(query_text.lower()):
        if len(raw) < 2 or raw in _FTS_STOPWORDS or raw in tokens:
            continue
        tokens.append(raw)
    if not tokens:
        return None
    return " | ".join(f"{tok}:*" for tok in tokens[:12])


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: UUID
    document_id: UUID
    document_title: str
    source_uri: str
    chunk_index: int
    content: str
    metadata_json: dict[str, Any]
    similarity: float


async def search_tenant_chunks(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    query_embedding: list[float],
    query_text: str | None = None,
    top_k: int = 5,
    use_hybrid: bool = True,
    document_id: UUID | None = None,
    source_type: str | None = None,
    use_reranker: bool = True,
    diversity_lambda: float = 0.78,
) -> list[RetrievedChunk]:
    """Run vector HNSW + optional Postgres FTS merged via RRF + optional reranker inside RLS."""
    candidate_limit = max(top_k * 3, 15)
    distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
    similarity_expr = (1.0 - distance_expr).label("similarity")

    vec_stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            Document.source_uri,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.metadata_json,
            similarity_expr,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == "indexed")
    )
    if document_id is not None:
        vec_stmt = vec_stmt.where(DocumentChunk.document_id == document_id)
    if source_type is not None:
        vec_stmt = vec_stmt.where(Document.source_type == source_type)
    vec_stmt = vec_stmt.order_by(distance_expr.asc()).limit(candidate_limit)

    # enable_vector_scan=True sets `SET LOCAL hnsw.iterative_scan = relaxed_order`
    async with tenant_db_session(
        session_factory, tenant_id, enable_vector_scan=True
    ) as session:
        vec_rows = (await session.execute(vec_stmt)).all()

        fts_rows = []
        fts_or_expr = _build_fts_or_query(query_text) if (use_hybrid and query_text) else None
        if fts_or_expr:
            ts_vec = func.to_tsvector("simple", DocumentChunk.content)
            ts_query = func.to_tsquery("simple", fts_or_expr)
            fts_rank = func.ts_rank_cd(ts_vec, ts_query).label("fts_rank")
            fts_stmt = (
                select(
                    DocumentChunk.id,
                    DocumentChunk.document_id,
                    Document.title,
                    Document.source_uri,
                    DocumentChunk.chunk_index,
                    DocumentChunk.content,
                    DocumentChunk.metadata_json,
                    similarity_expr,
                    fts_rank,
                )
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(Document.status == "indexed", ts_vec.op("@@")(ts_query))
            )
            if document_id is not None:
                fts_stmt = fts_stmt.where(DocumentChunk.document_id == document_id)
            if source_type is not None:
                fts_stmt = fts_stmt.where(Document.source_type == source_type)
            fts_stmt = fts_stmt.order_by(fts_rank.desc()).limit(candidate_limit)
            fts_rows = (await session.execute(fts_stmt)).all()

    if not fts_rows:
        candidates = [
            RetrievedChunk(
                chunk_id=r.id,
                document_id=r.document_id,
                document_title=r.title,
                source_uri=r.source_uri,
                chunk_index=r.chunk_index,
                content=r.content,
                metadata_json=r.metadata_json,
                similarity=float(r.similarity),
            )
            for r in vec_rows
        ]
        if use_reranker and query_text and query_text.strip():
            return rerank_chunks(
                query_text, candidates, top_k=top_k, diversity_lambda=diversity_lambda
            )
        return candidates[:top_k]

    # Fuse vector and keyword rankings via Reciprocal Rank Fusion
    rrf_scores: dict[UUID, float] = {}
    row_by_id: dict[UUID, Any] = {}
    fts_matched_ids: set[UUID] = set()

    for rank, r in enumerate(vec_rows, start=1):
        row_by_id[r.id] = r
        rrf_scores[r.id] = rrf_scores.get(r.id, 0.0) + (1.0 / (_RRF_K + rank))

    for rank, r in enumerate(fts_rows, start=1):
        row_by_id[r.id] = r
        fts_matched_ids.add(r.id)
        rrf_scores[r.id] = rrf_scores.get(r.id, 0.0) + (1.0 / (_RRF_K + rank))

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
    candidates = []
    for cid in ranked_ids[:candidate_limit]:
        r = row_by_id[cid]
        # Exact FTS hits get a 0.75 floor so rare identifiers clear the confidence gate
        eff_sim = max(float(r.similarity), 0.75 if cid in fts_matched_ids else 0.0)
        candidates.append(
            RetrievedChunk(
                chunk_id=r.id,
                document_id=r.document_id,
                document_title=r.title,
                source_uri=r.source_uri,
                chunk_index=r.chunk_index,
                content=r.content,
                metadata_json=r.metadata_json,
                similarity=eff_sim,
            )
        )

    if use_reranker and query_text and query_text.strip():
        return rerank_chunks(
            query_text, candidates, top_k=top_k, diversity_lambda=diversity_lambda
        )
    return candidates[:top_k]


async def list_tenant_section_headings(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    limit: int = 6,
) -> list[str]:
    """Return the most populous distinct section heading_paths across indexed tenant docs."""
    heading_expr = DocumentChunk.metadata_json["heading_path"].astext
    stmt = (
        select(heading_expr.label("heading_path"), func.count(DocumentChunk.id).label("cnt"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.status == "indexed",
            heading_expr.is_not(None),
            heading_expr != "",
        )
        .group_by(heading_expr)
        .order_by(func.count(DocumentChunk.id).desc())
        .limit(limit)
    )
    async with tenant_db_session(session_factory, tenant_id) as session:
        rows = (await session.execute(stmt)).all()
    return [
        str(r.heading_path).strip()
        for r in rows
        if r.heading_path and str(r.heading_path).strip()
    ]


async def search_stratified_document_chunks(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    document_id: UUID,
    query_embedding: list[float],
    bands: int = 4,
    per_band: int = 3,
    min_chunks_for_stratification: int = 16,
) -> list[list[RetrievedChunk]]:
    """Retrieve top relevant chunks from each positional band of a large document.

    Splits a large document into `bands` equal chunk_index ranges (e.g. 4 quartiles)
    and returns the top `per_band` vector-matched chunks per band inside RLS so broad
    queries cover the beginning, middle, and end (e.g. Core Systems, Skills, Uniques,
    and Bug Fixes) even when plain-text files lack Markdown headings.
    """
    distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding)
    similarity_expr = (1.0 - distance_expr).label("similarity")

    async with tenant_db_session(
        session_factory, tenant_id, enable_vector_scan=True
    ) as session:
        bounds = (
            await session.execute(
                select(
                    func.min(DocumentChunk.chunk_index),
                    func.max(DocumentChunk.chunk_index),
                    func.count(DocumentChunk.id),
                )
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(
                    Document.status == "indexed",
                    DocumentChunk.document_id == document_id,
                )
            )
        ).one()
        min_idx, max_idx, total_count = bounds
        if (
            min_idx is None
            or max_idx is None
            or int(total_count) < min_chunks_for_stratification
            or bands <= 1
        ):
            return []

        span = int(max_idx) - int(min_idx) + 1
        band_results: list[list[RetrievedChunk]] = []
        for b in range(bands):
            lo = int(min_idx) + (b * span) // bands
            hi = int(min_idx) + ((b + 1) * span) // bands - 1
            if b == bands - 1:
                hi = int(max_idx)
            if lo > hi:
                continue

            band_stmt = (
                select(
                    DocumentChunk.id,
                    DocumentChunk.document_id,
                    Document.title,
                    Document.source_uri,
                    DocumentChunk.chunk_index,
                    DocumentChunk.content,
                    DocumentChunk.metadata_json,
                    similarity_expr,
                )
                .join(Document, Document.id == DocumentChunk.document_id)
                .where(
                    Document.status == "indexed",
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.chunk_index >= lo,
                    DocumentChunk.chunk_index <= hi,
                )
                .order_by(distance_expr.asc())
                .limit(per_band)
            )
            rows = (await session.execute(band_stmt)).all()
            band_results.append(
                [
                    RetrievedChunk(
                        chunk_id=r.id,
                        document_id=r.document_id,
                        document_title=r.title,
                        source_uri=r.source_uri,
                        chunk_index=r.chunk_index,
                        content=r.content,
                        metadata_json=r.metadata_json,
                        similarity=float(r.similarity),
                    )
                    for r in rows
                ]
            )
    return band_results


async def fetch_all_document_chunks(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    document_id: UUID | None = None,
    max_chunks: int = 300,
) -> list[RetrievedChunk]:
    """Load indexed document chunks in exact reading order inside RLS for Deep Read."""
    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            Document.title,
            Document.source_uri,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.metadata_json,
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == "indexed")
    )
    if document_id is not None:
        stmt = stmt.where(DocumentChunk.document_id == document_id)
    stmt = stmt.order_by(Document.created_at.desc(), DocumentChunk.chunk_index.asc()).limit(
        max_chunks
    )

    async with tenant_db_session(session_factory, tenant_id) as session:
        rows = (await session.execute(stmt)).all()

    return [
        RetrievedChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            document_title=r.title,
            source_uri=r.source_uri,
            chunk_index=r.chunk_index,
            content=r.content,
            metadata_json=r.metadata_json,
            similarity=1.0,
        )
        for r in rows
    ]


async def list_tenant_documents_summary(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """List ready tenant documents with chunk counts under PostgreSQL FORCE RLS."""
    capped_limit = max(1, min(limit, 50))
    async with tenant_db_session(session_factory, tenant_id) as session:
        stmt = (
            select(
                Document.id,
                Document.title,
                Document.source_type,
                Document.source_uri,
                func.count(DocumentChunk.id).label("chunk_count"),
            )
            .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
            .where(Document.status == "ready")
            .group_by(Document.id)
            .order_by(Document.created_at.desc())
            .limit(capped_limit)
        )
        rows = (await session.execute(stmt)).all()

    return [
        {
            "document_id": str(row.id),
            "title": row.title,
            "source_type": row.source_type,
            "source_uri": row.source_uri,
            "chunk_count": int(row.chunk_count or 0),
        }
        for row in rows
    ]


async def read_tenant_document_section(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    document_title: str,
    section_query: str | None = None,
    max_chunks: int = 6,
) -> list[RetrievedChunk]:
    """Read ordered chunks from a specific tenant document/section under FORCE RLS."""
    capped = max(1, min(max_chunks, 10))
    title_pattern = f"%{document_title.strip()}%"
    section_clean = (section_query or "").strip()

    async with tenant_db_session(session_factory, tenant_id) as session:
        stmt = (
            select(DocumentChunk, Document.title, Document.source_uri)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(Document.status == "ready")
            .where(Document.title.ilike(title_pattern))
            .order_by(DocumentChunk.chunk_index.asc())
        )
        if section_clean:
            sec_pat = f"%{section_clean}%"
            stmt = stmt.where(
                DocumentChunk.metadata_json["heading_path"].astext.ilike(sec_pat)
                | DocumentChunk.content.ilike(sec_pat)
            )
        rows = (await session.execute(stmt.limit(capped))).all()

    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_title=doc_title,
            source_uri=source_uri,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            metadata_json=dict(chunk.metadata_json or {}),
            # High deterministic score so targeted section reads surface in Verification Sheet
            similarity=0.95,
        )
        for chunk, doc_title, source_uri in rows
    ]
