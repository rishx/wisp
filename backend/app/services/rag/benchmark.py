"""Reproducible offline RAG benchmark comparing Vector-only, Hybrid RRF, and Hybrid + Reranker."""

import re
import time
from dataclasses import dataclass

from app.services.rag.evaluator import mrr_score, recall_at_k
from app.services.rag.reranker import rerank_chunks

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


@dataclass(frozen=True)
class BenchmarkDoc:
    document_title: str
    content: str
    metadata_json: dict[str, object]
    similarity: float


@dataclass(frozen=True)
class BenchmarkQuery:
    query: str
    expected_title: str
    candidates: list[BenchmarkDoc]


@dataclass(frozen=True)
class ModeMetrics:
    mode: str
    recall_at_1: float
    recall_at_3: float
    mrr: float
    avg_latency_ms: float


DEFAULT_BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(
        query="What is the refund window for unopened items?",
        expected_title="Refund Policy",
        candidates=[
            BenchmarkDoc("Company Overview", "We serve teams globally.", {}, 0.78),
            BenchmarkDoc("Shipping Guide", "Express delivery takes 2 days.", {}, 0.74),
            BenchmarkDoc(
                "Refund Policy",
                "Unopened items qualify for a 14-day refund window.",
                {"heading_path": "Policies > Refund Window"},
                0.71,
            ),
        ],
    ),
    BenchmarkQuery(
        query="What is the enterprise SLA uptime guarantee?",
        expected_title="Enterprise SLA",
        candidates=[
            BenchmarkDoc("Starter Plan", "Includes community support.", {}, 0.76),
            BenchmarkDoc(
                "Enterprise SLA",
                "Enterprise SLA includes a 99.95% uptime guarantee.",
                {"heading_path": "Enterprise > SLA Uptime"},
                0.70,
            ),
            BenchmarkDoc("Billing FAQ", "Invoices are issued monthly.", {}, 0.73),
        ],
    ),
    BenchmarkQuery(
        query="How does PostgreSQL RLS isolate tenant data?",
        expected_title="Security Architecture",
        candidates=[
            BenchmarkDoc("Quickstart", "Run docker compose up to start locally.", {}, 0.75),
            BenchmarkDoc("API Reference", "Pass Bearer JWT in Authorization header.", {}, 0.72),
            BenchmarkDoc(
                "Security Architecture",
                "PostgreSQL FORCE RLS isolates every tenant_id row using NOBYPASSRLS.",
                {"heading_path": "Security > Tenant Isolation (RLS)"},
                0.69,
            ),
        ],
    ),
    BenchmarkQuery(
        query="What file formats are supported for upload?",
        expected_title="Ingestion Guide",
        candidates=[
            BenchmarkDoc("Pricing", "Free tier supports local testing.", {}, 0.74),
            BenchmarkDoc(
                "Ingestion Guide",
                "Upload PDF, DOCX, TXT, MD, CSV, and JSON files safely.",
                {"heading_path": "Ingestion > Supported File Formats"},
                0.71,
            ),
            BenchmarkDoc("Widget Docs", "Embed Shadow DOM script on your website.", {}, 0.72),
        ],
    ),
]


def _fts_rank_score(query: str, doc: BenchmarkDoc) -> float:
    q_tokens = set(_TOKEN_RE.findall(query.lower()))
    d_tokens = set(_TOKEN_RE.findall(f"{doc.document_title} {doc.content}".lower()))
    return len(q_tokens & d_tokens) / max(1, len(q_tokens))


def _hybrid_rrf(query: str, docs: list[BenchmarkDoc]) -> list[BenchmarkDoc]:
    vec_order = sorted(docs, key=lambda d: d.similarity, reverse=True)
    fts_order = sorted(docs, key=lambda d: _fts_rank_score(query, d), reverse=True)
    scores: dict[str, float] = {}
    by_title = {d.document_title: d for d in docs}
    for rank, d in enumerate(vec_order, start=1):
        scores[d.document_title] = scores.get(d.document_title, 0.0) + (1.0 / (60 + rank))
    for rank, d in enumerate(fts_order, start=1):
        scores[d.document_title] = scores.get(d.document_title, 0.0) + (1.0 / (60 + rank))
    return [by_title[t] for t in sorted(scores, key=lambda k: scores[k], reverse=True)]


def run_retrieval_benchmark(
    queries: list[BenchmarkQuery] | None = None,
) -> list[ModeMetrics]:
    """Compare Vector-only, Hybrid RRF, and Hybrid RRF + Reranker on the benchmark suite."""
    dataset = queries or DEFAULT_BENCHMARK_QUERIES
    modes = ("Vector-only", "Hybrid RRF", "Hybrid RRF + Reranker")
    output: list[ModeMetrics] = []

    for mode in modes:
        r1_list: list[float] = []
        r3_list: list[float] = []
        mrr_list: list[float] = []
        lat_list: list[float] = []

        for item in dataset:
            t0 = time.perf_counter()
            if mode == "Vector-only":
                ranked = sorted(item.candidates, key=lambda d: d.similarity, reverse=True)
            elif mode == "Hybrid RRF":
                ranked = _hybrid_rrf(item.query, item.candidates)
            else:
                rrf = _hybrid_rrf(item.query, item.candidates)
                ranked = rerank_chunks(item.query, rrf, top_k=len(rrf))
            lat_list.append((time.perf_counter() - t0) * 1000.0)

            titles = [d.document_title for d in ranked]
            r1_list.append(recall_at_k(titles, [item.expected_title], k=1))
            r3_list.append(recall_at_k(titles, [item.expected_title], k=3))
            mrr_list.append(mrr_score(titles, [item.expected_title]))

        n = max(1, len(dataset))
        output.append(
            ModeMetrics(
                mode=mode,
                recall_at_1=round(sum(r1_list) / n, 4),
                recall_at_3=round(sum(r3_list) / n, 4),
                mrr=round(sum(mrr_list) / n, 4),
                avg_latency_ms=round(sum(lat_list) / n, 4),
            )
        )
    return output


def format_benchmark_markdown(metrics: list[ModeMetrics]) -> str:
    """Format benchmark results as a clean Markdown table for README.md."""
    lines = [
        "| Retrieval Mode | Recall@1 | Recall@3 | MRR | Avg Rerank Latency |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for m in metrics:
        lines.append(
            f"| {m.mode} | {m.recall_at_1:.2f} | {m.recall_at_3:.2f} "
            f"| {m.mrr:.2f} | {m.avg_latency_ms:.3f} ms |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_benchmark_markdown(run_retrieval_benchmark()))
