"""Pydantic v2 schemas for document ingestion, listing, and metadata-filtered search."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class UrlIngestRequest(BaseModel):
    """Request body for SSRF-hardened URL ingestion."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=2048)
    title: str | None = Field(default=None, min_length=1, max_length=500)


class ApiSourceIngestRequest(BaseModel):
    """Request body for SSRF-hardened JSON API ingestion."""

    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=2048)
    title: str = Field(min_length=1, max_length=500)
    headers: dict[str, str] = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    """Metadata view of an indexed tenant document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    tenant_id: UUID
    source_type: str
    title: str
    source_uri: str
    content_hash: str
    embedding_model: str
    status: str
    chunk_count: int
    created_at: datetime


class DocumentSearchRequest(BaseModel):
    """Semantic search query against a tenant's pgvector HNSW index."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    document_id: UUID | None = None
    source_type: str | None = Field(default=None, max_length=16)


class SearchChunkResult(BaseModel):
    """Single ranked chunk with cosine similarity score."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    source_uri: str
    chunk_index: int
    content: str
    metadata_json: dict[str, Any]
    similarity: float


class DocumentSearchResponse(BaseModel):
    """Top-K semantic search response."""

    tenant_id: UUID
    query: str
    results: list[SearchChunkResult]
