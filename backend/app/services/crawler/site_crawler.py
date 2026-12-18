"""SSRF-hardened bounded same-origin BFS website crawler (max 15 pages, 2 MB/page, 10s timeout)."""

from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from app.services.crawler.ssrf import FetchedPage, SSRFError, fetch_public_url
from app.services.ingestion.parsers import ParsedSection, parse_html_to_markdown

HARD_MAX_PAGES = 15
SKIP_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
        ".ico",
        ".css",
        ".js",
        ".pdf",
        ".zip",
        ".mp4",
        ".mp3",
        ".woff",
        ".woff2",
        ".ttf",
    }
)

PageFetcher = Callable[[str], Awaitable[FetchedPage]]


@dataclass(frozen=True)
class CrawledPage:
    """One sanitized page extracted by the bounded crawler."""

    url: str
    title: str
    raw_bytes: bytes
    sections: list[ParsedSection]


@dataclass(frozen=True)
class CrawlResult:
    """Aggregated result of a bounded site crawl."""

    pages: list[CrawledPage]
    failed_urls: list[str]


def _normalize_same_origin_url(candidate: str, seed_host: str) -> str | None:
    """Return normalized URL if it is http/https on the exact same host and not a static asset."""
    clean, _frag = urldefrag(candidate.strip())
    parsed = urlparse(clean)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if (parsed.hostname or "").lower() != seed_host:
        return None
    path_lower = parsed.path.lower()
    if any(path_lower.endswith(ext) for ext in SKIP_EXTENSIONS):
        return None
    # Normalize trailing slash for deduplication
    normalized = parsed._replace(path=parsed.path.rstrip("/") or "/").geturl()
    return normalized


def _extract_links(html_bytes: bytes, base_url: str, seed_host: str) -> list[str]:
    """Extract same-origin anchor links from HTML."""
    soup = BeautifulSoup(html_bytes.decode("utf-8", errors="replace"), "html.parser")
    found: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        absolute = urljoin(base_url, href)
        normalized = _normalize_same_origin_url(absolute, seed_host)
        if normalized:
            found.append(normalized)
    return found


async def crawl_site(
    seed_url: str,
    *,
    max_pages: int = HARD_MAX_PAGES,
    max_bytes_per_page: int = 2 * 1024 * 1024,
    timeout_seconds: float = 10.0,
    fetcher: PageFetcher | None = None,
) -> CrawlResult:
    """BFS-crawl up to max_pages (hard cap 15) on the seed hostname with full SSRF validation."""
    capped_pages = max(1, min(max_pages, HARD_MAX_PAGES))
    parsed_seed = urlparse(seed_url.strip())
    seed_host = (parsed_seed.hostname or "").lower()
    if not seed_host:
        raise SSRFError("Seed URL must include a valid hostname.")

    async def _default_fetch(target_url: str) -> FetchedPage:
        return await fetch_public_url(
            target_url,
            max_bytes=max_bytes_per_page,
            timeout_seconds=timeout_seconds,
        )

    fetch_fn = fetcher or _default_fetch
    start_url = _normalize_same_origin_url(seed_url, seed_host)
    if not start_url:
        raise SSRFError("Seed URL must be an http/https webpage.")

    visited: set[str] = set()
    queue: deque[str] = deque([start_url])
    crawled: list[CrawledPage] = []
    failed: list[str] = []

    while queue and len(crawled) < capped_pages:
        current = queue.popleft()
        if current in visited:
            continue
        visited.add(current)

        try:
            page = await fetch_fn(current)
        except Exception:
            failed.append(current)
            continue

        title, sections = parse_html_to_markdown(page.body, page.content_type)
        if sections:
            crawled.append(
                CrawledPage(
                    url=page.final_url,
                    title=title,
                    raw_bytes=page.body,
                    sections=sections,
                )
            )

        if len(crawled) < capped_pages and page.content_type in {
            "text/html",
            "application/xhtml+xml",
        }:
            for link in _extract_links(page.body, page.final_url, seed_host):
                if link not in visited:
                    queue.append(link)

    return CrawlResult(pages=crawled, failed_urls=failed)
