"""Unit tests for Step 1.8: document version replace & chunk diff."""

import inspect

from app.api.v1.documents import upload_document
from app.services.ingestion.pipeline import compute_chunk_diff, ingest_sections_for_tenant


def test_compute_chunk_diff_counts_added_removed_unchanged() -> None:
    old_chunks = [
        "Refunds take 7 days.",
        "Support hours are 9am-6pm.",
        "Legacy shipping rate is $10.",
    ]
    new_chunks = [
        "Refunds take 14 days.",
        "Support hours are 9am-6pm.",
        "Express shipping is free over $50.",
    ]
    diff = compute_chunk_diff(old_chunks, new_chunks)
    assert diff == {"added": 2, "removed": 2, "unchanged": 1}


def test_upload_and_pipeline_expose_replace_flag() -> None:
    pipe_sig = inspect.signature(ingest_sections_for_tenant)
    assert "replace_existing" in pipe_sig.parameters
    assert pipe_sig.parameters["replace_existing"].default is False

    api_sig = inspect.signature(upload_document)
    assert "replace" in api_sig.parameters
