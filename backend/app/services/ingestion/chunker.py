"""Structure-aware overlap chunker preserving Markdown/document heading paths."""

import re
from dataclasses import dataclass
from typing import Any

from app.services.ingestion.parsers import ParsedSection

# ~4 chars/token heuristic: 1400 chars ~= 350 tokens, 220 chars ~= 55-token overlap
DEFAULT_CHUNK_CHARS = 1400
DEFAULT_OVERLAP_CHARS = 220

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+([A-Z][^\n]{2,80})$")


@dataclass(frozen=True)
class TextChunk:
    """Single chunk ready for embedding and insertion into document_chunks."""

    chunk_index: int
    content: str
    metadata_json: dict[str, Any]


@dataclass(frozen=True)
class _HeadingBlock:
    heading_path: str | None
    text: str


def _split_into_heading_blocks(text: str) -> list[_HeadingBlock]:
    """Group text under hierarchical heading paths (e.g. 'Policies > Refunds')."""
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    blocks: list[_HeadingBlock] = []

    def _current_path() -> str | None:
        if not heading_stack:
            return None
        return " > ".join(title for _, title in heading_stack)

    def _flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            blocks.append(_HeadingBlock(heading_path=_current_path(), text=body))
        current_lines.clear()

    for raw_line in lines:
        stripped = raw_line.strip()
        md_match = _MD_HEADING_RE.match(stripped)
        num_match = None if md_match else _NUM_HEADING_RE.match(stripped)

        if md_match:
            _flush()
            level = len(md_match.group(1))
            title = md_match.group(2).strip("# ").strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            if title:
                heading_stack.append((level, title))
            current_lines.append(stripped)
            continue

        if num_match and len(stripped) <= 90 and not stripped.endswith("."):
            _flush()
            level = num_match.group(1).count(".") + 1
            title = num_match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            current_lines.append(stripped)
            continue

        current_lines.append(raw_line)

    _flush()
    return blocks


def _split_text(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    """Split text into overlapping windows preferring paragraph/sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)

    while start < total_len:
        end = min(start + chunk_chars, total_len)
        if end < total_len:
            # Prefer breaking on a paragraph or sentence boundary inside the last 25% of window
            min_break = start + int(chunk_chars * 0.75)
            break_pos = cleaned.rfind("\n\n", min_break, end)
            if break_pos == -1:
                break_pos = cleaned.rfind(". ", min_break, end)
                if break_pos != -1:
                    break_pos += 1
            if break_pos != -1:
                end = break_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        start = max(end - overlap_chars, start + 1)

    return chunks


def chunk_sections(
    sections: list[ParsedSection],
    *,
    source_title: str,
    source_uri: str,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[TextChunk]:
    """Chunk parsed document sections while preserving title, URI, page, and heading_path."""
    results: list[TextChunk] = []
    idx = 0
    for section in sections:
        blocks = _split_into_heading_blocks(section.text)
        for block in blocks:
            pieces = _split_text(block.text, chunk_chars, overlap_chars)
            for piece_idx, piece in enumerate(pieces):
                content = piece
                if block.heading_path and piece_idx > 0:
                    prefix = f"[Section: {block.heading_path}]\n"
                    if not content.startswith(prefix):
                        content = f"{prefix}{content}"

                meta: dict[str, Any] = {
                    "source_title": source_title,
                    "source_uri": source_uri,
                }
                if section.page is not None:
                    meta["page"] = section.page
                if block.heading_path:
                    meta["heading_path"] = block.heading_path

                results.append(TextChunk(chunk_index=idx, content=content, metadata_json=meta))
                idx += 1
    return results
