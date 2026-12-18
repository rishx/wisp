"""End-to-end tenant-scoped document and URL ingestion pipeline with version replace & diff."""

import hashlib
from collections import Counter
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models.tenant_models import Document, DocumentChunk
from app.db.session import tenant_db_session
from app.services.ingestion.chunker import chunk_sections
from app.services.ingestion.parsers import ParsedSection, SourceType
from app.services.rag.embeddings import EmbeddingProvider


class DuplicateDocumentError(ValueError):
    """Raised when the same content_hash is already indexed for this tenant."""


def compute_chunk_diff(old_contents: list[str], new_contents: list[str]) -> dict[str, int]:
    """Compute added, removed, and unchanged chunk counts between two document versions."""
    old_counts = Counter(c.strip() for c in old_contents if c.strip())
    new_counts = Counter(c.strip() for c in new_contents if c.strip())
    unchanged = sum((old_counts & new_counts).values())
    removed = sum((old_counts - new_counts).values())
    added = sum((new_counts - old_counts).values())
    return {"added": added, "removed": removed, "unchanged": unchanged}


async def ingest_sections_for_tenant(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    tenant_id: UUID,
    source_type: SourceType,
    title: str,
    source_uri: str,
    raw_bytes: bytes,
    sections: list[ParsedSection],
    embedder: EmbeddingProvider,
    replace_existing: bool = False,
) -> Document:
    """Chunk, embed, and store a document + its vector chunks inside tenant RLS.

    When replace_existing=True, any previous version with the same source_uri is
    cascade-deleted (removing stale chunks) and replaced with the updated chunks.
    """
    chunks = chunk_sections(sections, source_title=title, source_uri=source_uri)
    if not chunks:
        raise ValueError("No extractable text found in document.")

    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    diff_summary: dict[str, int] | None = None

    # Check deduplication before paying for embeddings
    async with tenant_db_session(session_factory, tenant_id) as session:
        existing_same = (
            await session.execute(
                select(Document).where(Document.content_hash == content_hash)
            )
        ).scalar_one_or_none()
        if existing_same is not None:
            raise DuplicateDocumentError(
                f"Document with identical content already exists (id={existing_same.id})."
            )

        if replace_existing:
            prior_docs = list(
                (
                    await session.execute(
                        select(Document).where(Document.source_uri == source_uri)
                    )
                )
                .scalars()
                .all()
            )
            if prior_docs:
                prior_ids = [d.id for d in prior_docs]
                old_chunks = list(
                    (
                        await session.execute(
                            select(DocumentChunk.content).where(
                                DocumentChunk.document_id.in_(prior_ids)
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                diff_summary = compute_chunk_diff(old_chunks, [c.content for c in chunks])

    vectors = await embedder.embed_texts([c.content for c in chunks])

    async with tenant_db_session(session_factory, tenant_id) as session:
        if replace_existing:
            prior_docs = list(
                (
                    await session.execute(
                        select(Document).where(Document.source_uri == source_uri)
                    )
                )
                .scalars()
                .all()
            )
            for old_doc in prior_docs:
                await session.delete(old_doc)
            if prior_docs:
                await session.flush()

        doc = Document(
            tenant_id=tenant_id,
            source_type=source_type,
            title=title,
            source_uri=source_uri,
            content_hash=content_hash,
            embedding_model=embedder.model_name,
            status="indexed",
            chunk_count=len(chunks),
        )
        session.add(doc)
        await session.flush()

        for chunk, vector in zip(chunks, vectors, strict=True):
            meta = dict(chunk.metadata_json)
            if diff_summary is not None:
                meta["version_diff"] = diff_summary
            session.add(
                DocumentChunk(
                    tenant_id=tenant_id,
                    document_id=doc.id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    metadata_json=meta,
                    embedding=vector,
                )
            )
        await session.flush()
        await session.refresh(doc)
        return doc
