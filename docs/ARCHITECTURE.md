# Wisp System Architecture

## High-Level Data & Security Flow

```mermaid
flowchart TB
    subgraph Channels["Client Channels"]
        W["Embeddable Shadow DOM Widget (~3.3 kB)"]
        C["Research Desk Console (/console/)"]
        I["Internal Employee Bot (Authenticated Access)"]
        WA["WhatsApp Inbound + Pre-AI Gate"]
    end

    subgraph Edge["FastAPI Async Monolith (aabe_app NOBYPASSRLS)"]
        GUARD["Deterministic Guards: Kill Switch, Origin Allowlist, Valkey Rate Limit, Scoped JWTs, PII + Injection Filter"]
        INGEST["Structure-Aware Ingestion: .pdf (OCR fallback), .docx, .txt, .md, .csv, .json, API JSON, SSRF URLs + replace=true"]
        ENGINE["Agentic RAG Engine: Hybrid RRF (k=60) + MMR (lambda=0.78), 4-Band Coverage, Deep Read (300 Chunks), Live URL Grounding, Max 3 Tool Steps"]
        APPROVALS["Idempotent Human Approval Queue & Two-Way CRM Adapters (HubSpot + Signed Webhooks)"]
    end

    subgraph Infra["100% Permissive-License Infrastructure"]
        PG["PostgreSQL 16 + pgvector 0.8.0 (FORCE RLS + HNSW + GIN FTS)"]
        VK["Valkey 8 (BSD-3-Clause: Rate Limits, Locks, Queues)"]
        LLM["LiteLLM Proxy (MIT: Virtual Keys + Spend Caps)"]
        LF["Optional Langfuse v4 + ClickHouse (MIT / Apache-2.0)"]
    end

    W --> GUARD
    C --> GUARD
    I --> GUARD
    WA --> GUARD

    GUARD --> ENGINE
    GUARD --> INGEST
    INGEST --> PG
    INGEST --> LLM
    ENGINE --> PG
    ENGINE --> VK
    ENGINE --> LLM
    ENGINE --> APPROVALS
    ENGINE -.-> LF
```

## Multi-Tenant Isolation Guarantee

1. **Role Separation:** Alembic migrations connect as the table-owner role (`aabe_owner`). FastAPI and background workers connect exclusively as the restricted runtime role (`aabe_app` — `NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS`). Startup validation refuses `postgres` or `aabe_owner`.
2. **PostgreSQL `FORCE ROW LEVEL SECURITY`:** Every tenant-scoped table (`documents`, `document_chunks`, `conversations`, `messages`, `leads`, `approvals`, `demo_events`) enforces RLS policies bound to `current_setting('app.current_tenant_id', true)::uuid`.
3. **Scoped Token Separation:** HS256 JWTs carry an explicit `token_type` (`operator`, `tenant_user`, or `widget`) so public widget tokens can never access operator or internal-employee endpoints.
4. **Deterministic Guardrails:** Inbound messages pass through `guardrails.py` to block prompt injections and redact sensitive PII/credentials before hitting the LLM or logs; structured JSON outputs are verified with a bounded 1-retry corrective loop.
