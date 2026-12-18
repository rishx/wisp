"""Sub-Phase 3.3 unit tests: Pass 1 retrieval confidence grading & 1-retry corrective RAG cap."""

from uuid import uuid4

from app.services.rag.corrective import MAX_CORRECTIVE_RAG_RETRIES, grade_pass1_retrieval
from app.services.rag.retriever import RetrievedChunk


def _chunk(content: str, *, similarity: float, heading: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Policies",
        source_uri="upload://policies.md",
        chunk_index=0,
        content=content,
        metadata_json={"heading_path": heading} if heading else {},
        similarity=similarity,
    )


def test_corrective_retry_cap_is_strictly_one() -> None:
    assert MAX_CORRECTIVE_RAG_RETRIES == 1


def test_confident_pass1_skips_corrective_retry() -> None:
    grade = grade_pass1_retrieval(
        query="What is the enterprise refund policy window?",
        chunks=[
            _chunk(
                "Our enterprise refund policy provides a 30-day window for full refunds.",
                similarity=0.88,
                heading="Refund Policy",
            )
        ],
        confidence_threshold=0.35,
    )
    assert grade.is_confident is True
    assert grade.recommended_action == "none"
    assert grade.reason == "pass1_sufficient"
    assert grade.keyword_coverage >= 0.75


def test_empty_chunks_trigger_corrective_retry() -> None:
    grade = grade_pass1_retrieval(
        query="What is the SLA uptime guarantee?",
        chunks=[],
        confidence_threshold=0.35,
    )
    assert grade.is_confident is False
    assert grade.reason == "no_chunks_found"
    assert grade.recommended_action == "query_rewrite_wider_top_k"


def test_below_threshold_similarity_triggers_corrective_retry() -> None:
    grade = grade_pass1_retrieval(
        query="What is the SLA uptime guarantee?",
        chunks=[_chunk("SLA uptime guarantee is 99.9%.", similarity=0.22)],
        confidence_threshold=0.35,
    )
    assert grade.is_confident is False
    assert grade.reason == "below_similarity_threshold"
    assert grade.recommended_action == "query_rewrite_wider_top_k"


def test_borderline_similarity_with_weak_keyword_coverage_triggers_retry() -> None:
    grade = grade_pass1_retrieval(
        query="What is the HIPAA compliance audit retention schedule?",
        chunks=[_chunk("Welcome to our general onboarding guide.", similarity=0.45)],
        confidence_threshold=0.35,
    )
    assert grade.is_confident is False
    assert grade.reason == "weak_keyword_coverage"
    assert grade.keyword_coverage < 0.35
    assert grade.recommended_action == "query_rewrite_wider_top_k"
