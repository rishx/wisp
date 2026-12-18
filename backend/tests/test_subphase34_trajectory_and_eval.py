"""Sub-Phase 3.4 unit tests: per-step trajectory logging and retrieval/evaluator gates."""

import time
from uuid import uuid4

from app.services.rag.benchmark import run_retrieval_benchmark
from app.services.rag.evaluator import compute_groundedness_score
from app.services.rag.retriever import RetrievedChunk
from app.services.rag.trajectory import TurnTrajectoryTracker, attach_trajectory_to_usage


def test_trajectory_tracker_records_step_latencies_and_preserves_token_usage() -> None:
    tracker = TurnTrajectoryTracker(
        route="agentic_loop",
        route_reasons=["comparative_query"],
    )
    t0 = time.perf_counter()
    tracker.record_step("retrieve", started_at=t0, meta={"chunks_found": 6})
    tracker.corrective_retries = 1
    tracker.record_step("corrective_rag_retry", started_at=t0, meta={"chunks_found": 10})
    tracker.tool_step_count = 1
    tracker.record_step("tool:read_document_section", started_at=t0, meta={"status": "executed"})
    tracker.record_step("synthesize", started_at=t0, meta={"citations_count": 2})

    payload = tracker.to_payload()
    assert payload["route"] == "agentic_loop"
    assert payload["step_count"] == 4
    assert payload["tool_step_count"] == 1
    assert payload["corrective_retries"] == 1
    assert payload["total_latency_ms"] >= 0
    assert [s["step"] for s in payload["steps"]] == [
        "retrieve",
        "corrective_rag_retry",
        "tool:read_document_section",
        "synthesize",
    ]

    merged = attach_trajectory_to_usage(
        {"prompt_tokens": 1200, "completion_tokens": 250, "total_tokens": 1450},
        payload,
    )
    assert merged["prompt_tokens"] == 1200
    assert merged["total_tokens"] == 1450
    assert merged["trajectory"]["step_count"] == 4


def test_retrieval_benchmark_maintains_recall_and_mrr_baseline() -> None:
    metrics = run_retrieval_benchmark()
    by_mode = {m.mode: m for m in metrics}
    # Hybrid RRF + deterministic reranker must hold >= 1.00 Recall@1 and MRR baseline
    best = next(m for name, m in by_mode.items() if "Rerank" in name or "MMR" in name)
    assert best.recall_at_1 >= 1.0
    assert best.mrr >= 1.0


def test_evaluator_groundedness_distinguishes_supported_vs_ungrounded_answers() -> None:
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_title="Refund Policy",
        source_uri="upload://refunds.md",
        chunk_index=0,
        content="Unopened items qualify for a full refund within 30 days of delivery.",
        metadata_json={"heading_path": "Returns"},
        similarity=0.92,
    )
    grounded = compute_groundedness_score(
        "Unopened items qualify for a full refund within 30 days of delivery [Source: Refund Policy].",
        [chunk],
    )
    ungrounded = compute_groundedness_score(
        "Quantum teleportation flights depart from Mars every Tuesday.",
        [chunk],
    )
    assert grounded > ungrounded
    assert grounded >= 0.5
