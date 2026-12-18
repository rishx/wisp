"""Unit tests for Step 1.2: calibrated second-stage reranker and retriever filter contract."""

import inspect
from dataclasses import dataclass

from app.services.rag.reranker import rerank_chunks
from app.services.rag.retriever import search_tenant_chunks


@dataclass(frozen=True)
class _FakeChunk:
    document_title: str
    content: str
    metadata_json: dict[str, object]
    similarity: float


def test_reranker_promotes_exact_heading_and_preserves_calibrated_similarity() -> None:
    c1 = _FakeChunk(
        document_title="General Notes",
        content="We offer many services across regions.",
        metadata_json={},
        similarity=0.72,
    )
    c2 = _FakeChunk(
        document_title="Policies",
        content="Refund window is 14 days for unopened items.",
        metadata_json={"heading_path": "Policies > Refund Window"},
        similarity=0.68,
    )
    ranked = rerank_chunks("What is the refund window?", [c1, c2], top_k=2)
    assert ranked[0].document_title == "Policies"
    # Similarity score must stay calibrated so confidence gate is never inflated
    assert ranked[0].similarity == 0.68


def test_reranker_handles_edge_cases_and_top_k_cap() -> None:
    c1 = _FakeChunk("Doc A", "Alpha beta gamma.", {}, 0.80)
    c2 = _FakeChunk("Doc B", "Delta epsilon zeta.", {}, 0.79)
    c3 = _FakeChunk("Doc C", "Exact phrase match for enterprise SLA.", {}, 0.75)

    assert rerank_chunks("anything", [], top_k=3) == []
    assert rerank_chunks("anything", [c1], top_k=3) == [c1]

    ranked = rerank_chunks("enterprise SLA", [c1, c2, c3], top_k=2)
    assert len(ranked) == 2
    assert ranked[0].document_title == "Doc C"


def test_retriever_accepts_optional_metadata_filters_and_reranker_flag() -> None:
    sig = inspect.signature(search_tenant_chunks)
    assert "document_id" in sig.parameters
    assert sig.parameters["document_id"].default is None
    assert "source_type" in sig.parameters
    assert sig.parameters["source_type"].default is None
    assert "use_reranker" in sig.parameters
    assert sig.parameters["use_reranker"].default is True
