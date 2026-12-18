"""Deterministic RAG evaluation metrics (Recall@K, MRR, Groundedness, Citation Coverage)."""

import re
from dataclasses import dataclass
from typing import Protocol

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "all", "an", "and", "any", "are", "as", "at", "be", "been",
        "but", "by", "can", "could", "do", "does", "for", "from", "had", "has",
        "have", "here", "how", "i", "if", "in", "into", "is", "it", "its", "just",
        "may", "me", "more", "my", "no", "not", "of", "on", "only", "or", "our",
        "out", "please", "should", "so", "some", "such", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "to", "too",
        "us", "very", "was", "we", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "would", "yes", "you", "your",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_CITATION_TAG_RE = re.compile(r"\[Source:[^\]]+\]")


class _TextHolder(Protocol):
    content: str


@dataclass(frozen=True)
class EvalCase:
    """Single golden RAG test case for CI or offline benchmark runs."""

    case_id: str
    query: str
    retrieved_titles: list[str]
    expected_titles: list[str]
    answer: str
    answer_citations: list[str]
    evidence_texts: list[str]


@dataclass(frozen=True)
class EvalCaseResult:
    case_id: str
    recall_at_k: float
    mrr: float
    groundedness: float
    citation_coverage: float
    passed: bool


@dataclass(frozen=True)
class EvalSummary:
    total_cases: int
    recall_at_k: float
    mrr: float
    avg_groundedness: float
    citation_coverage: float
    pass_rate: float
    results: list[EvalCaseResult]


def _meaningful_tokens(text: str) -> set[str]:
    cleaned = _CITATION_TAG_RE.sub("", text).lower()
    return {w for w in _WORD_RE.findall(cleaned) if w not in _STOPWORDS}


def compute_groundedness_score(answer: str, chunks: list[_TextHolder]) -> float:
    """Return fraction (0.0-1.0) of meaningful answer tokens supported by retrieved evidence."""
    answer_tokens = _meaningful_tokens(answer)
    if not answer_tokens or not chunks:
        return 0.0
    evidence_tokens: set[str] = set()
    for chunk in chunks:
        evidence_tokens.update(_meaningful_tokens(chunk.content))
    if not evidence_tokens:
        return 0.0
    supported = len(answer_tokens & evidence_tokens)
    return round(min(1.0, supported / len(answer_tokens)), 4)


def recall_at_k(retrieved: list[str], relevant: list[str], *, k: int = 5) -> float:
    """Compute Recall@K over normalized document identifiers or titles."""
    rel_set = {r.strip().lower() for r in relevant if r.strip()}
    if not rel_set:
        return 1.0
    top_set = {r.strip().lower() for r in retrieved[:k] if r.strip()}
    return round(len(rel_set & top_set) / len(rel_set), 4)


def mrr_score(retrieved: list[str], relevant: list[str]) -> float:
    """Compute Mean Reciprocal Rank for the first relevant item in retrieved results."""
    rel_set = {r.strip().lower() for r in relevant if r.strip()}
    if not rel_set:
        return 1.0
    for idx, item in enumerate(retrieved, start=1):
        if item.strip().lower() in rel_set:
            return round(1.0 / idx, 4)
    return 0.0


def citation_coverage(answer_citations: list[str], expected_titles: list[str]) -> float:
    """Compute fraction of expected sources cited in the final answer."""
    exp_set = {t.strip().lower() for t in expected_titles if t.strip()}
    if not exp_set:
        return 1.0
    got_set = {c.strip().lower() for c in answer_citations if c.strip()}
    return round(len(exp_set & got_set) / len(exp_set), 4)


@dataclass(frozen=True)
class _SimpleEvidence:
    content: str


def evaluate_rag_case(
    case: EvalCase,
    *,
    k: int = 5,
    min_groundedness: float = 0.5,
) -> EvalCaseResult:
    """Score one RAG evaluation case deterministically."""
    rec = recall_at_k(case.retrieved_titles, case.expected_titles, k=k)
    mrr = mrr_score(case.retrieved_titles, case.expected_titles)
    grounded = compute_groundedness_score(
        case.answer,
        [_SimpleEvidence(content=txt) for txt in case.evidence_texts],
    )
    cit_cov = citation_coverage(case.answer_citations, case.expected_titles)
    passed = rec >= 1.0 and grounded >= min_groundedness and cit_cov >= 1.0
    return EvalCaseResult(
        case_id=case.case_id,
        recall_at_k=rec,
        mrr=mrr,
        groundedness=grounded,
        citation_coverage=cit_cov,
        passed=passed,
    )


def run_eval_suite(
    cases: list[EvalCase],
    *,
    k: int = 5,
    min_groundedness: float = 0.5,
) -> EvalSummary:
    """Aggregate deterministic RAG metrics across a golden evaluation dataset."""
    if not cases:
        return EvalSummary(
            total_cases=0,
            recall_at_k=0.0,
            mrr=0.0,
            avg_groundedness=0.0,
            citation_coverage=0.0,
            pass_rate=0.0,
            results=[],
        )
    results = [evaluate_rag_case(c, k=k, min_groundedness=min_groundedness) for c in cases]
    n = len(results)
    return EvalSummary(
        total_cases=n,
        recall_at_k=round(sum(r.recall_at_k for r in results) / n, 4),
        mrr=round(sum(r.mrr for r in results) / n, 4),
        avg_groundedness=round(sum(r.groundedness for r in results) / n, 4),
        citation_coverage=round(sum(r.citation_coverage for r in results) / n, 4),
        pass_rate=round(sum(1 for r in results if r.passed) / n, 4),
        results=results,
    )
