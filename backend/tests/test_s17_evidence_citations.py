"""Unit tests for Step 1.7: click-to-verify evidence payload on ChatTurnResponse."""

from uuid import uuid4

from app.schemas.chat import ChatTurnResponse
from app.services.rag.engine import build_evidence_payload
from app.services.rag.retriever import RetrievedChunk


def test_build_evidence_payload_preserves_heading_page_and_excerpt() -> None:
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="policy.pdf",
        source_uri="upload://policy.pdf",
        chunk_index=0,
        content="Refunds are processed within 14 business days of approval.",
        metadata_json={"page": 4, "heading_path": "Policies > Refunds"},
        similarity=0.91234,
    )
    items = build_evidence_payload([chunk])
    assert len(items) == 1
    assert items[0].document_title == "policy.pdf"
    assert items[0].page == 4
    assert items[0].heading_path == "Policies > Refunds"
    assert items[0].similarity == 0.9123
    assert "14 business days" in items[0].excerpt

    resp = ChatTurnResponse(
        conversation_id=uuid4(),
        answer="Refunds take 14 business days.",
        citations=["policy.pdf"],
        confidence_score=0.9123,
        stage="qualifying",
        status="bot",
        needs_human=False,
        is_after_hours=False,
        evidence=items,
    )
    assert len(resp.evidence) == 1
    assert resp.evidence[0].heading_path == "Policies > Refunds"
