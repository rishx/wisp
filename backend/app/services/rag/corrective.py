"""Deterministic Pass 1 retrieval confidence grader for capped 1-retry corrective RAG."""

import re
from dataclasses import dataclass
from typing import Literal

from app.services.rag.retriever import RetrievedChunk

# Hard cap: never allow unbounded corrective retrieval loops
MAX_CORRECTIVE_RAG_RETRIES = 1

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "after", "also", "and", "are", "can", "could", "does", "for",
        "from", "have", "help", "how", "into", "more", "our", "please", "tell",
        "that", "the", "their", "them", "there", "these", "they", "this", "was",
        "were", "what", "when", "where", "which", "who", "why", "will", "with",
        "would", "you", "your",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9_-]{3,}")

CorrectiveAction = Literal["none", "query_rewrite_wider_top_k"]


@dataclass(frozen=True)
class RetrievalConfidenceGrade:
    """Pass 1 retrieval quality grade deciding whether 1 corrective pass is warranted."""

    is_confident: bool
    top_similarity: float
    keyword_coverage: float
    recommended_action: CorrectiveAction
    reason: str


def _extract_meaningful_keywords(query: str) -> list[str]:
    seen: list[str] = []
    for tok in _TOKEN_RE.findall(query.lower()):
        if tok not in _STOPWORDS and tok not in seen:
            seen.append(tok)
    return seen[:12]


def grade_pass1_retrieval(
    *,
    query: str,
    chunks: list[RetrievedChunk],
    confidence_threshold: float,
    min_keyword_coverage: float = 0.35,
) -> RetrievalConfidenceGrade:
    """Grade Pass 1 reranked scores and lexical coverage across top retrieved chunks.

    Returns ``is_confident=False`` when recall is empty, below ``confidence_threshold``,
    or borderline with weak keyword coverage so the engine runs at most 1 corrective
    retrieval pass (query rewrite + wider top_k).
    """
    if not chunks:
        return RetrievalConfidenceGrade(
            is_confident=False,
            top_similarity=0.0,
            keyword_coverage=0.0,
            recommended_action="query_rewrite_wider_top_k",
            reason="no_chunks_found",
        )

    top_similarity = float(chunks[0].similarity)
    keywords = _extract_meaningful_keywords(query)
    if not keywords:
        keyword_coverage = 1.0
    else:
        top_text = " ".join(
            f"{c.document_title} {c.metadata_json.get('heading_path', '')} {c.content}"
            for c in chunks[:3]
        ).lower()
        matched = sum(1 for kw in keywords if kw in top_text)
        keyword_coverage = matched / len(keywords)

    if top_similarity < confidence_threshold:
        return RetrievalConfidenceGrade(
            is_confident=False,
            top_similarity=top_similarity,
            keyword_coverage=keyword_coverage,
            recommended_action="query_rewrite_wider_top_k",
            reason="below_similarity_threshold",
        )

    # Borderline similarity with weak lexical overlap triggers 1 wider corrective pass
    borderline_ceiling = min(0.82, confidence_threshold + 0.25)
    if top_similarity < borderline_ceiling and keyword_coverage < min_keyword_coverage:
        return RetrievalConfidenceGrade(
            is_confident=False,
            top_similarity=top_similarity,
            keyword_coverage=keyword_coverage,
            recommended_action="query_rewrite_wider_top_k",
            reason="weak_keyword_coverage",
        )

    return RetrievalConfidenceGrade(
        is_confident=True,
        top_similarity=top_similarity,
        keyword_coverage=keyword_coverage,
        recommended_action="none",
        reason="pass1_sufficient",
    )
