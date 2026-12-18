"""SSRF-hardened URL validation and bounded HTTP fetcher."""

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

import httpx

ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {"text/html", "text/plain", "application/xhtml+xml"}
)
MAX_REDIRECTS = 3


class SSRFError(ValueError):
    """Raised when a target URL violates SSRF, scheme, redirect, size, or MIME policies."""


@dataclass(frozen=True)
class FetchedPage:
    """Sanitized response from a validated public web URL."""

    final_url: str
    content_type: str
    body: bytes


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True if an IPv4/IPv6 address is private, loopback, link-local, or reserved."""
    ip = ipaddress.ip_address(ip_str)
    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:127.0.0.1) before checking
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


async def validate_public_url(url: str) -> str:
    """Validate URL scheme, reject embedded credentials, DNS-resolve, and block internal IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise SSRFError(f"Unsupported URL scheme '{parsed.scheme}'. Only http/https allowed.")
    if not parsed.hostname:
        raise SSRFError("URL must include a valid hostname.")
    if parsed.username or parsed.password:
        raise SSRFError("Credentials embedded in URLs are forbidden.")

    hostname = parsed.hostname.strip().lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise SSRFError(f"Hostname '{hostname}' is blocked by SSRF policy.")

    # Resolve all A/AAAA records first so DNS rebinding / private CNAMEs are caught
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        addr_info = await asyncio.to_thread(
            socket.getaddrinfo, hostname, port, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise SSRFError(f"DNS resolution failed for '{hostname}'.") from exc

    if not addr_info:
        raise SSRFError(f"No DNS records found for '{hostname}'.")

    for entry in addr_info:
        ip_str = str(entry[4][0])
        if _is_forbidden_ip(ip_str):
            raise SSRFError(f"Target IP '{ip_str}' for '{hostname}' is blocked by SSRF policy.")

    return parsed.geturl()


async def fetch_public_url(
    url: str,
    *,
    max_bytes: int = 2 * 1024 * 1024,
    timeout_seconds: float = 10.0,
    client: httpx.AsyncClient | None = None,
    extra_content_types: frozenset[str] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> FetchedPage:
    """Fetch a public URL with per-hop SSRF re-validation, Content-Type allowlist, and size cap."""
    current_url = await validate_public_url(url)
    allowed_types = (
        ALLOWED_CONTENT_TYPES | extra_content_types
        if extra_content_types
        else ALLOWED_CONTENT_TYPES
    )
    req_headers = {
        "User-Agent": "Wisp-Agentic-RAG/1.0 (https://github.com/rishx/wisp)",
        "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if extra_headers:
        for k, v in extra_headers.items():
            if k.lower() not in {"host", "content-length"}:
                req_headers[k] = v

    owns_client = client is None
    http_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        follow_redirects=False,  # Mandatory: we validate every redirect hop manually
        headers=req_headers,
    )

    try:
        for _hop in range(MAX_REDIRECTS + 1):
            async with http_client.stream("GET", current_url, headers=req_headers) as resp:
                # Re-validate every redirect Location before following
                if resp.status_code in {301, 302, 303, 307, 308}:
                    location = resp.headers.get("location")
                    if not location:
                        raise SSRFError("Redirect response missing Location header.")
                    next_url = urljoin(current_url, location)
                    current_url = await validate_public_url(next_url)
                    continue

                if resp.status_code >= 400:
                    raise SSRFError(f"Upstream URL returned HTTP {resp.status_code}.")

                raw_ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if raw_ct not in allowed_types:
                    raise SSRFError(
                        f"Disallowed Content-Type '{raw_ct}'. "
                        f"Allowed: {sorted(allowed_types)}"
                    )

                # Enforce hard streaming byte cap so huge responses cannot exhaust RAM
                chunks: list[bytes] = []
                total = 0
                async for piece in resp.aiter_bytes():
                    if total + len(piece) > max_bytes:
                        if raw_ct in {"text/html", "text/plain", "text/markdown"}:
                            remaining = max_bytes - total
                            if remaining > 0:
                                chunks.append(piece[:remaining])
                            break
                        raise SSRFError(
                            f"Response exceeded max allowed size of {max_bytes} bytes."
                        )
                    total += len(piece)
                    chunks.append(piece)

                return FetchedPage(
                    final_url=current_url,
                    content_type=raw_ct,
                    body=b"".join(chunks),
                )

        raise SSRFError(f"Exceeded maximum allowed redirects ({MAX_REDIRECTS}).")
    finally:
        if owns_client:
            await http_client.aclose()
