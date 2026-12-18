"""Tests for MMR section-diversity reranking on multi-section documents."""

from dataclasses import dataclass, field
from typing import Any

from app.services.rag.reranker import rerank_chunks


@dataclass
class _StubChunk:
    document_title: str
    content: str
    similarity: float
    metadata_json: dict[str, Any] = field(default_factory=dict)


def test_mmr_diversity_spreads_across_document_sections():
    chunks = [
        _StubChunk(
            document_title="patch_notes.txt",
            content="Unique item A buffed increased damage previously 10 now 20",
            similarity=0.82,
            metadata_json={"heading_path": "Unique Items"},
        ),
        _StubChunk(
            document_title="patch_notes.txt",
            content="Unique item B buffed increased damage previously 15 now 25",
            similarity=0.81,
            metadata_json={"heading_path": "Unique Items"},
        ),
        _StubChunk(
            document_title="patch_notes.txt",
            content="Unique item C nerfed reduced spirit previously 100 now 60",
            similarity=0.80,
            metadata_json={"heading_path": "Unique Items"},
        ),
        _StubChunk(
            document_title="patch_notes.txt",
            content="Critical strike overhaul removed crit chance from passive skill tree",
            similarity=0.78,
            metadata_json={"heading_path": "Mechanics & Passives"},
        ),
        _StubChunk(
            document_title="patch_notes.txt",
            content="Bleed and poison damage over time buffed doubled base duration",
            similarity=0.77,
            metadata_json={"heading_path": "Damage Over Time"},
        ),
    ]

    ranked = rerank_chunks("what is buffed and nerfed", chunks, top_k=3)
    headings = {c.metadata_json["heading_path"] for c in ranked}

    # Slot 1 stays highest relevance; remaining slots pull distinct sections instead of 3 Unique Items
    assert ranked[0].content.startswith("Unique item A")
    assert len(headings) >= 3
    assert "Mechanics & Passives" in headings
    assert "Damage Over Time" in headings
