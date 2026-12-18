"""Unit tests for Step 1.3: SSRF-hardened JSON API ingestion and document search filters."""

from uuid import uuid4

import pytest

from app.api.v1.documents import router as documents_router
from app.schemas.documents import ApiSourceIngestRequest, DocumentSearchRequest
from app.services.crawler.ssrf import SSRFError, fetch_public_url


def test_document_search_request_supports_optional_filters() -> None:
    doc_id = uuid4()
    req = DocumentSearchRequest(query="pricing", top_k=4, document_id=doc_id, source_type="pdf")
    assert req.document_id == doc_id
    assert req.source_type == "pdf"

    plain = DocumentSearchRequest(query="pricing")
    assert plain.document_id is None
    assert plain.source_type is None


def test_api_source_schema_and_route_registered() -> None:
    payload = ApiSourceIngestRequest(
        url="https://api.example.com/v1/faq",
        title="Public FAQ API",
        headers={"Accept": "application/json"},
    )
    assert payload.title == "Public FAQ API"

    paths = {route.path for route in documents_router.routes}
    assert "/tenants/{tenant_id}/documents/api-source" in paths


@pytest.mark.asyncio
async def test_fetch_public_url_blocks_ssrf_for_json_api_sources() -> None:
    with pytest.raises(SSRFError):
        await fetch_public_url(
            "http://127.0.0.1:8000/internal",
            extra_content_types=frozenset({"application/json"}),
        )
    with pytest.raises(SSRFError):
        await fetch_public_url(
            "http://localhost/admin",
            extra_content_types=frozenset({"application/json"}),
        )
