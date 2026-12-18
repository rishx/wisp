"""Tenant document upload, SSRF-hardened URL & API ingestion, listing, search, and deletion."""

from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import CurrentOperatorDep, DbSessionDep, SettingsDep
from app.db.models.global_models import Tenant
from app.db.models.tenant_models import Document
from app.db.session import tenant_db_session
from app.schemas.documents import (
    ApiSourceIngestRequest,
    DocumentResponse,
    DocumentSearchRequest,
    DocumentSearchResponse,
    SearchChunkResult,
    UrlIngestRequest,
)
from app.services.crawler.ssrf import SSRFError, fetch_public_url
from app.services.ingestion.parsers import (
    DocumentValidationError,
    parse_api_json_to_sections,
    parse_document_bytes,
    parse_html_to_markdown,
    sanitize_filename,
    verify_magic_bytes,
)
from app.services.ingestion.pipeline import DuplicateDocumentError, ingest_sections_for_tenant
from app.services.rag.embeddings import EmbeddingProvider, LiteLLMEmbeddingClient
from app.services.rag.retriever import search_tenant_chunks

router = APIRouter(prefix="/tenants/{tenant_id}/documents", tags=["documents"])


def get_embedding_provider(request: Request, settings: SettingsDep) -> EmbeddingProvider:
    """Build the default LiteLLM embedding provider (overridable cleanly in pytest)."""
    return LiteLLMEmbeddingClient(settings=settings, http_client=request.app.state.http_client)


EmbedderDep = Annotated[EmbeddingProvider, Depends(get_embedding_provider)]


async def _ensure_tenant_exists(session: AsyncSession, tenant_id: UUID) -> Tenant:
    tenant = (
        await session.execute(select(Tenant).where(Tenant.id == tenant_id))
    ).scalar_one_or_none()
    if tenant is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Tenant not found.")
    return tenant


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    tenant_id: UUID,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
    replace: bool = Query(default=False),
    file: UploadFile = File(...),  # noqa: B008
) -> Document:
    """Upload, magic-byte verify, chunk, embed, and index PDF/DOCX/TXT/MD/CSV/JSON files."""
    await _ensure_tenant_exists(global_session, tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory

    try:
        clean_name, source_type = sanitize_filename(file.filename or "")
        raw_bytes = await file.read(settings.max_upload_bytes + 1)
        verify_magic_bytes(raw_bytes, source_type, settings.max_upload_bytes)
        sections = parse_document_bytes(raw_bytes, source_type, filename=clean_name)
        return await ingest_sections_for_tenant(
            session_factory,
            tenant_id=tenant_id,
            source_type=source_type,
            title=clean_name,
            source_uri=f"upload://{clean_name}",
            raw_bytes=raw_bytes,
            sections=sections,
            embedder=embedder,
            replace_existing=replace,
        )
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.post("/url", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def ingest_url(
    tenant_id: UUID,
    payload: UrlIngestRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
) -> Document:
    """Fetch a public URL with SSRF protection, convert HTML->Markdown, chunk, and index."""
    await _ensure_tenant_exists(global_session, tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory

    try:
        page = await fetch_public_url(
            payload.url,
            max_bytes=settings.max_url_fetch_bytes,
            timeout_seconds=settings.url_fetch_timeout_seconds,
        )
        extracted_title, sections = parse_html_to_markdown(page.body, page.content_type)
        return await ingest_sections_for_tenant(
            session_factory,
            tenant_id=tenant_id,
            source_type="url",
            title=payload.title or extracted_title,
            source_uri=page.final_url,
            raw_bytes=page.body,
            sections=sections,
            embedder=embedder,
        )
    except SSRFError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.post("/api-source", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def ingest_api_source(
    tenant_id: UUID,
    payload: ApiSourceIngestRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    settings: SettingsDep,
    embedder: EmbedderDep,
) -> Document:
    """Fetch an SSRF-validated public JSON API endpoint, format it, chunk, and index."""
    await _ensure_tenant_exists(global_session, tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory

    try:
        page = await fetch_public_url(
            payload.url,
            max_bytes=settings.max_url_fetch_bytes,
            timeout_seconds=settings.url_fetch_timeout_seconds,
            extra_content_types=frozenset({"application/json"}),
            extra_headers=payload.headers,
        )
        sections = parse_api_json_to_sections(page.body, payload.title)
        return await ingest_sections_for_tenant(
            session_factory,
            tenant_id=tenant_id,
            source_type="url",
            title=payload.title,
            source_uri=page.final_url,
            raw_bytes=page.body,
            sections=sections,
            embedder=embedder,
        )
    except (SSRFError, DocumentValidationError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DuplicateDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    tenant_id: UUID,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
) -> list[Document]:
    """List all indexed documents belonging to this tenant (enforced by RLS)."""
    await _ensure_tenant_exists(global_session, tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    async with tenant_db_session(session_factory, tenant_id) as session:
        result = await session.execute(select(Document).order_by(Document.created_at.desc()))
        return list(result.scalars().all())


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    tenant_id: UUID,
    document_id: UUID,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
) -> Response:
    """Delete a tenant document and cascade-delete all its pgvector chunks."""
    await _ensure_tenant_exists(global_session, tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    async with tenant_db_session(session_factory, tenant_id) as session:
        doc = (
            await session.execute(select(Document).where(Document.id == document_id))
        ).scalar_one_or_none()
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        await session.delete(doc)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/search", response_model=DocumentSearchResponse)
async def search_documents(
    tenant_id: UUID,
    payload: DocumentSearchRequest,
    request: Request,
    _operator: CurrentOperatorDep,
    global_session: DbSessionDep,
    embedder: EmbedderDep,
) -> DocumentSearchResponse:
    """Run top-K hybrid search with optional document/source_type filters inside RLS."""
    await _ensure_tenant_exists(global_session, tenant_id)
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_session_factory
    query_vec = (await embedder.embed_texts([payload.query]))[0]
    chunks = await search_tenant_chunks(
        session_factory,
        tenant_id=tenant_id,
        query_embedding=query_vec,
        query_text=payload.query,
        top_k=payload.top_k,
        document_id=payload.document_id,
        source_type=payload.source_type,
    )
    return DocumentSearchResponse(
        tenant_id=tenant_id,
        query=payload.query,
        results=[
            SearchChunkResult(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_title=c.document_title,
                source_uri=c.source_uri,
                chunk_index=c.chunk_index,
                content=c.content,
                metadata_json=c.metadata_json,
                similarity=c.similarity,
            )
            for c in chunks
        ],
    )
