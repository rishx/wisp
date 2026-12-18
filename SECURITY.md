# Security Policy

## Supported Version

Wisp is actively maintained on the `main` branch.

## Built-In Security Controls

- **Database Isolation:** PostgreSQL Row-Level Security (RLS) enforced on every tenant-scoped table (`NOBYPASSRLS` application role).
- **SSRF Protection:** Outbound URL ingestion, JSON API ingestion, `fetch_public_webpage`, and approved webhook dispatch validate schemes, resolve DNS, and reject private, loopback, link-local, and reserved IPs on every redirect hop.
- **Bounded Tool Execution:** Static Pydantic v2 tool registry (`extra="forbid"`), per-tenant allowlists, hard 3-step loop cap, and mandatory Human Approval Queue gating for write/outbound actions.
- **Deterministic Guardrails:** Input prompt-injection screening, sensitive PII redaction (cards, Aadhaar, PAN, SSN, API keys), and Output Guard citation/PII verification before responses are returned or streamed.
- **Authentication & Rate Limiting:** Argon2id password hashing, JWT Bearer tokens, and Valkey-backed IP/tenant rate limiting on login and widget endpoints.

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.
Use GitHub's private **Security Advisories** tab on this repository to report vulnerabilities with reproduction steps and impact details.
