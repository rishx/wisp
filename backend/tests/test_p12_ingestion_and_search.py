"""Unit and integration tests for Batch P1.2: SSRF, upload magic-bytes, chunking, HNSW search."""

import io
import os
from uuid import uuid4

import httpx
import pytest
from docx import Document as DocxDocument
from sqlalchemy import delete

from app.api.v1.documents import get_embedding_provider
from app.core.config import get_settings
from app.core.security import create_operator_token, hash_password
from app.db.models.global_models import Operator, Tenant
from app.db.session import build_engine, build_session_factory
from app.main import create_app
from app.services.crawler.ssrf import SSRFError, validate_public_url
from app.services.ingestion.chunker import chunk_sections
from app.services.ingestion.parsers import (
    DocumentValidationError,
    ParsedSection,
    parse_document_bytes,
    parse_html_to_markdown,
    sanitize_filename,
    verify_magic_bytes,
)


class _DeterministicTestEmbedder:
    """Offline 768-dim embedder using orthogonal basis vectors per keyword for exact HNSW tests."""

    model_name = "test-deterministic-768"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 768
            if "dental" in lower or "cleaning" in lower:
                vec[0] = 1.0
            elif "solar" in lower or "panel" in lower:
                vec[1] = 1.0
            else:
                vec[2] = 1.0
            vectors.append(vec)
        return vectors


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "http://127.0.0.1:8000/admin",
        "http://localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://[::1]:5432/",
        "https://user:pass@example.com/",
    ],
)
async def test_ssrf_blocks_private_and_invalid_urls(bad_url: str) -> None:
    """SSRF validator must reject non-HTTP schemes, credentials, loopback, and metadata IPs."""
    with pytest.raises(SSRFError):
        await validate_public_url(bad_url)


def test_upload_validation_and_magic_bytes() -> None:
    """Rejects path traversal, disallowed extensions, and spoofed PDF magic bytes."""
    clean, stype = sanitize_filename("../../folder/pricing.txt")
    assert clean == "pricing.txt"
    assert stype == "txt"

    with pytest.raises(DocumentValidationError):
        sanitize_filename("malware.exe")

    # Spoofed PDF without %PDF- header must fail
    with pytest.raises(DocumentValidationError):
        verify_magic_bytes(b"NOT A REAL PDF", "pdf", max_bytes=1024)

    # Valid DOCX built in-memory passes magic-byte + word/document.xml check
    buf = io.BytesIO()
    doc = DocxDocument()
    doc.add_paragraph("Root canal consultation costs INR 1500.")
    doc.save(buf)
    docx_bytes = buf.getvalue()
    verify_magic_bytes(docx_bytes, "docx", max_bytes=1024 * 1024)
    sections = parse_document_bytes(docx_bytes, "docx")
    assert len(sections) == 1
    assert "INR 1500" in sections[0].text


def test_html_to_markdown_and_overlap_chunker() -> None:
    """HTML scripts/nav are stripped to clean Markdown and chunked with overlap."""
    html = (
        b"<html><head><title>Pricing</title><script>alert(1)</script></head>"
        b"<body><nav>Menu</nav><h1>Plans</h1><p>Starter plan is INR 9999/month.</p></body></html>"
    )
    title, sections = parse_html_to_markdown(html, "text/html")
    assert title == "Pricing"
    assert "alert(1)" not in sections[0].text
    assert "Starter plan" in sections[0].text

    long_text = " ".join([f"Sentence {i} about services." for i in range(120)])
    chunks = chunk_sections(
        [ParsedSection(text=long_text, page=2)],
        source_title="Brochure.pdf",
        source_uri="upload://Brochure.pdf",
        chunk_chars=500,
        overlap_chars=100,
    )
    assert len(chunks) >= 3
    assert chunks[0].metadata_json["page"] == 2
    assert chunks[0].metadata_json["source_title"] == "Brochure.pdf"


@pytest.mark.integration
async def test_document_upload_rls_hnsw_search_and_delete() -> None:
    """Live proof: upload -> pgvector HNSW search isolated per tenant -> delete cascades chunks."""
    if os.getenv("AABE_RUN_INTEGRATION") != "1":
        pytest.skip("Set $env:AABE_RUN_INTEGRATION='1' to run live P1.2 integration test")

    settings = get_settings()
    engine = build_engine(settings)
    session_factory = build_session_factory(engine)
    suffix = uuid4().hex[:8]
    tenant_a_id = uuid4()
    tenant_b_id = uuid4()

    async with session_factory() as s:
        async with s.begin():
            op = Operator(
                email=f"doc-admin-{suffix}@aabe-test.com",
                password_hash=hash_password("Str0ngPass-P12!"),
                role="admin",
                is_active=True,
            )
            s.add(op)
            s.add_all(
                [
                    Tenant(id=tenant_a_id, slug=f"dental-{suffix}", name="Dental Clinic A"),
                    Tenant(id=tenant_b_id, slug=f"solar-{suffix}", name="Solar Corp B"),
                ]
            )
            await s.flush()
            op_id = op.id

    token, _ = create_operator_token(operator_id=op_id, role="admin", settings=settings)
    headers = {"Authorization": f"Bearer {token}"}

    try:
        app = create_app(settings)
        app.dependency_overrides[get_embedding_provider] = lambda: _DeterministicTestEmbedder()

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Upload dental doc to Tenant A
                up_a = await client.post(
                    f"/api/v1/tenants/{tenant_a_id}/documents/upload",
                    headers=headers,
                    files={
                        "file": (
                            "dental_faq.txt",
                            b"Dental cleaning takes 30 minutes and costs INR 1200.",
                            "text/plain",
                        )
                    },
                )
                assert up_a.status_code == 201, up_a.text
                doc_a_id = up_a.json()["id"]
                assert up_a.json()["chunk_count"] == 1

                # 2. Upload solar doc to Tenant B
                up_b = await client.post(
                    f"/api/v1/tenants/{tenant_b_id}/documents/upload",
                    headers=headers,
                    files={
                        "file": (
                            "solar_faq.txt",
                            b"Solar panel installation includes a 25-year warranty.",
                            "text/plain",
                        )
                    },
                )
                assert up_b.status_code == 201, up_b.text

                # 3. Search Tenant A for dental cleaning -> sees ONLY Tenant A chunk (~1.0 score)
                search_a = await client.post(
                    f"/api/v1/tenants/{tenant_a_id}/documents/search",
                    headers=headers,
                    json={"query": "How much is dental cleaning?", "top_k": 5},
                )
                assert search_a.status_code == 200, search_a.text
                results = search_a.json()["results"]
                assert len(results) == 1
                assert results[0]["document_id"] == doc_a_id
                assert results[0]["similarity"] > 0.99

                # 4. Delete Tenant A's document -> search returns 0 chunks
                del_resp = await client.delete(
                    f"/api/v1/tenants/{tenant_a_id}/documents/{doc_a_id}",
                    headers=headers,
                )
                assert del_resp.status_code == 204

                search_after = await client.post(
                    f"/api/v1/tenants/{tenant_a_id}/documents/search",
                    headers=headers,
                    json={"query": "dental cleaning", "top_k": 5},
                )
                assert search_after.status_code == 200
                assert search_after.json()["results"] == []
    finally:
        async with session_factory() as cleanup:
            async with cleanup.begin():
                await cleanup.execute(
                    delete(Tenant).where(Tenant.id.in_([tenant_a_id, tenant_b_id]))
                )
                await cleanup.execute(delete(Operator).where(Operator.id == op_id))
        await engine.dispose()
