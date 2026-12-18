"""Deterministic Origin / Referer domain allowlist enforcement for public widgets."""

from urllib.parse import urlparse


def _extract_host(header_value: str | None) -> str | None:
    if not header_value:
        return None
    parsed = urlparse(header_value.strip())
    if parsed.hostname:
        return parsed.hostname.lower().rstrip(".")
    return None


def _host_matches_rule(host: str, rule: str) -> bool:
    """Match exact domain (acme.com) or wildcard subdomain (*.acme.com) without suffix spoofing."""
    normalized = rule.strip().lower()
    if not normalized:
        return False
    # Allow operators to paste full URLs like https://acme.com into allowed_domains safely
    if "://" in normalized:
        normalized = _extract_host(normalized) or ""
    else:
        normalized = normalized.split(":")[0].rstrip(".")

    if normalized.startswith("*."):
        base = normalized[2:]
        return bool(base) and (host == base or host.endswith(f".{base}"))
    return host == normalized


def is_origin_allowed(
    *,
    allowed_domains: list[str],
    origin_header: str | None,
    referer_header: str | None,
) -> bool:
    """Return True if the request Origin/Referer matches the tenant's allowed_domains.

    If `allowed_domains` is empty (e.g., local testing), all origins are allowed.
    If `allowed_domains` is configured, a matching Origin or Referer host is mandatory.
    """
    if not allowed_domains:
        return True

    host = _extract_host(origin_header) or _extract_host(referer_header)
    if not host:
        return False

    return any(_host_matches_rule(host, rule) for rule in allowed_domains)
