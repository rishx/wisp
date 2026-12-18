"""Unit tests for Step 1.1: structure-aware heading-path chunking and multi-format parsers."""

import json

import pytest

from app.services.ingestion.chunker import chunk_sections
from app.services.ingestion.parsers import (
    DocumentValidationError,
    ParsedSection,
    parse_api_json_to_sections,
    parse_document_bytes,
    sanitize_filename,
)


def test_structure_aware_chunking_preserves_heading_paths() -> None:
    md_text = (
        "# Handbook\n\n"
        "## Refund Policy\n"
        + ("Customers may request a full refund within 14 days of purchase. " * 25)
        + "\n\n## Shipping\n"
        + "Standard shipping takes 3 to 5 business days."
    )
    chunks = chunk_sections(
        [ParsedSection(text=md_text, page=1)],
        source_title="handbook.md",
        source_uri="upload://handbook.md",
        chunk_chars=600,
        overlap_chars=100,
    )
    assert len(chunks) >= 3
    refund_chunks = [
        c for c in chunks if c.metadata_json.get("heading_path") == "Handbook > Refund Policy"
    ]
    shipping_chunks = [
        c for c in chunks if c.metadata_json.get("heading_path") == "Handbook > Shipping"
    ]
    assert len(refund_chunks) >= 2
    assert len(shipping_chunks) == 1
    assert refund_chunks[1].content.startswith("[Section: Handbook > Refund Policy]")


def test_multiformat_sanitization_and_parsing_maps_to_txt() -> None:
    clean_md, st_md = sanitize_filename("../notes/pricing.md")
    assert clean_md == "pricing.md"
    assert st_md == "txt"

    clean_csv, st_csv = sanitize_filename("catalog.csv")
    assert st_csv == "txt"
    csv_sections = parse_document_bytes(
        b"plan,price\nStarter,$19\nPro,$49\n",
        st_csv,
        filename=clean_csv,
    )
    assert len(csv_sections) == 1
    assert "plan: Starter | price: $19" in csv_sections[0].text

    clean_json, st_json = sanitize_filename("faq.json")
    assert st_json == "txt"
    json_sections = parse_document_bytes(
        json.dumps({"support": {"hours": "9am-6pm IST"}}).encode(),
        st_json,
        filename=clean_json,
    )
    assert "support.hours: 9am-6pm IST" in json_sections[0].text

    api_sections = parse_api_json_to_sections(b'[{"id": 1, "name": "Wisp"}]', "API Catalog")
    assert "# API Catalog" in api_sections[0].text
    assert "name: Wisp" in api_sections[0].text

    with pytest.raises(DocumentValidationError):
        parse_document_bytes(b"{broken json", "txt", filename="bad.json")
