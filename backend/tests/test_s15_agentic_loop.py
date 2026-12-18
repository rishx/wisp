"""Unit tests for Step 1.5: multi-step Agentic RAG planner, evidence merge, and eval harness."""

from dataclasses import dataclass
from uuid import uuid4

from app.schemas.chat import ChatTurnResponse
from app.services.rag.engine import (
    _merge_unique_chunks,
    decompose_compound_query,
    rewrite_low_evidence_query,
)
from app.services.rag.evaluator import (
    EvalCase,
    citation_coverage,
    compute_groundedness_score,
    mrr_score,
    recall_at_k,
    run_eval_suite,
)
from app.services.rag.retriever import RetrievedChunk


@dataclass(frozen=True)
class _FakeEvidence:
    content: str


def test_decompose_compound_query_splits_multi_part_questions() -> None:
    parts = decompose_compound_query(
        "What is the refund policy? How long does express shipping take?"
    )
    assert len(parts) == 2
    assert "refund policy" in parts[0].lower()
    assert "express shipping" in parts[1].lower()

    single = decompose_compound_query("What are your business hours?")
    assert single == ["What are your business hours?"]


def test_rewrite_low_evidence_query_extracts_keywords() -> None:
    rewritten = rewrite_low_evidence_query(
        "Hey can you please tell me what your enterprise SLA uptime guarantee is?"
    )
    assert "enterprise" in rewritten
    assert "sla" in rewritten
    assert "uptime" in rewritten
    assert "please" not in rewritten


def test_merge_unique_chunks_keeps_highest_similarity() -> None:
    cid = uuid4()
    did = uuid4()
    low = RetrievedChunk(cid, did, "Doc", "uri", 0, "text", {}, 0.55)
    high = RetrievedChunk(cid, did, "Doc", "uri", 0, "text", {}, 0.88)
    other = RetrievedChunk(uuid4(), did, "Doc2", "uri2", 1, "other", {}, 0.72)

    merged = _merge_unique_chunks([low], [high, other], limit=5)
    assert len(merged) == 2
    assert merged[0].chunk_id == cid
    assert merged[0].similarity == 0.88


def test_rag_eval_harness_and_groundedness() -> None:
    evidence = [_FakeEvidence("Refunds are processed within 14 business days.")]
    assert (
        compute_groundedness_score(
            "Refunds are processed within 14 business days.", evidence
        )
        >= 0.85
    )
    assert (
        compute_groundedness_score(
            "Quantum teleportation arrives next Tuesday on Mars.", evidence
        )
        < 0.2
    )
    assert recall_at_k(["a.md", "b.md"], ["b.md"], k=5) == 1.0
    assert mrr_score(["a.md", "b.md"], ["b.md"]) == 0.5
    assert citation_coverage(["Policy"], ["Policy"]) == 1.0

    summary = run_eval_suite(
        [
            EvalCase(
                case_id="refund-01",
                query="How long do refunds take?",
                retrieved_titles=["Policy"],
                expected_titles=["Policy"],
                answer="Refunds are processed within 14 business days.",
                answer_citations=["Policy"],
                evidence_texts=["Refunds are processed within 14 business days."],
            )
        ]
    )
    assert summary.total_cases == 1
    assert summary.pass_rate == 1.0


def test_chat_turn_response_preserves_list_str_citations_and_adds_agent_fields() -> None:
    resp = ChatTurnResponse(
        conversation_id=uuid4(),
        answer="Refunds take 14 business days.",
        citations=["Policy"],
        confidence_score=0.91,
        stage="qualifying",
        status="bot",
        needs_human=False,
        is_after_hours=False,
        agent_steps=[{"step": "retrieve", "chunks_found": 2}],
        groundedness_score=0.94,
    )
    assert resp.citations == ["Policy"]
    assert resp.groundedness_score == 0.94
    assert resp.agent_steps[0]["step"] == "retrieve"
