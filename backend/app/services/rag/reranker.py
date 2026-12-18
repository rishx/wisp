"""Second-stage reranker with MMR diversity across document sections."""

import re
from typing import Any, Protocol, TypeVar

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from", "how",
        "i", "in", "is", "it", "me", "my", "of", "on", "or", "our", "the", "to",
        "we", "what", "when", "where", "which", "who", "why", "with", "you", "your",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class _RankableChunk(Protocol):
    document_title: str
    content: str
    metadata_json: dict[str, Any]
    similarity: float


TChunk = TypeVar("TChunk", bound=_RankableChunk)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def rerank_chunks(
    query: str,
    chunks: list[TChunk],
    *,
    top_k: int,
    diversity_lambda: float = 0.78,
) -> list[TChunk]:
    """Re-order candidate chunks using relevance + Maximal Marginal Relevance (MMR) diversity.

    - Slot 1 is strictly the highest-relevance chunk (preserves Recall@1 / MRR).
    - Subsequent slots penalize chunks that duplicate tokens or share the exact same
      heading_path as already-selected chunks so broad queries span multiple sections
      of large documents instead of clustering in a single list.
    - Strictly preserves each chunk's original calibrated `similarity` score.
    """
    if len(chunks) <= 1 or top_k <= 0:
        return chunks[:top_k]

    cleaned_query = query.strip().lower()
    query_tokens = _content_tokens(cleaned_query)
    if not query_tokens:
        return chunks[:top_k]

    candidates: list[tuple[float, int, TChunk, set[str], str]] = []
    for idx, chunk in enumerate(chunks):
        content_lower = chunk.content.lower()
        chunk_tokens = _content_tokens(content_lower)
        overlap = len(query_tokens & chunk_tokens) / len(query_tokens)

        heading_raw = str(chunk.metadata_json.get("heading_path") or "").strip()
        heading_tokens = _content_tokens(f"{chunk.document_title} {heading_raw}")
        heading_overlap = (
            len(query_tokens & heading_tokens) / len(query_tokens) if heading_tokens else 0.0
        )

        phrase_bonus = 0.12 if len(cleaned_query) >= 6 and cleaned_query in content_lower else 0.0
        rank_score = (
            (0.60 * float(chunk.similarity))
            + (0.25 * overlap)
            + (0.15 * heading_overlap)
            + phrase_bonus
        )
        candidates.append((rank_score, -idx, chunk, chunk_tokens, heading_raw.lower()))

    # Keep the highest-relevance chunk in slot 1, then diversify remaining slots
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected: list[tuple[float, int, TChunk, set[str], str]] = [candidates[0]]
    remaining = candidates[1:]
    lam = min(1.0, max(0.0, diversity_lambda))

    while remaining and len(selected) < top_k:
        best_pos = 0
        best_mmr = float("-inf")
        for pos, cand in enumerate(remaining):
            rel, _, _, cand_tokens, cand_heading = cand
            max_red = 0.0
            for _, _, _, sel_tokens, sel_heading in selected:
                tok_sim = _jaccard(cand_tokens, sel_tokens)
                heading_pen = 0.35 if (cand_heading and cand_heading == sel_heading) else 0.0
                red = min(1.0, tok_sim + heading_pen)
                if red > max_red:
                    max_red = red
            mmr = (lam * rel) - ((1.0 - lam) * max_red)
            if mmr > best_mmr:
                best_mmr = mmr
                best_pos = pos
        selected.append(remaining.pop(best_pos))

    return [item[2] for item in selected]
