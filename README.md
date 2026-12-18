# Wisp — Self-Hosted Agentic RAG

[![CI](https://github.com/rishx/wisp/actions/workflows/ci.yml/badge.svg)](https://github.com/rishx/wisp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![PostgreSQL 16 + pgvector](https://img.shields.io/badge/PostgreSQL%2016-pgvector%200.8-336791)](https://github.com/pgvector/pgvector)

**Wisp** is a self-hosted, workspace-isolated **Agentic RAG** platform built in pure async Python and PostgreSQL 16 (`pgvector`) on a 100% permissive open-source stack. It combines adaptive query routing, hybrid vector + full-text retrieval, MMR diversity reranking, parallel Deep Read Map-Reduce, capped 1-retry corrective RAG, bounded 3-step tool calling with an idempotent Human Approval Queue, click-to-verify citations, and database-enforced `FORCE ROW LEVEL SECURITY` in one Docker Compose stack.

## Architecture & End-to-End Flow

```mermaid
flowchart LR
    U["Research Desk (/console/)<br/>& ~3.3 kB Shadow DOM Widget"] --> IG["1. Security & Input Guard<br/>(Scoped JWT, Rate Limit, Injection Block, PII Mask)"]
    IG --> RT{"2. Upfront Adaptive Router"}
    RT -- "Fast RAG<br/>(Simple Single-Fact)" --> FR["3a. 1-Pass Hybrid RRF + MMR<br/>(Zero Tool-Catalog Bloat)"]
    RT -- "Agentic Loop<br/>(Multi-Hop / Compare / CRM / URL)" --> AL["3b. Parallel 2-3 Sub-Queries<br/>+ 4-Band Coverage + KB/CRM/URL Tools<br/>(HARD_MAX_TOOL_STEPS = 3)"]
    RT -- "Deep Read Toggle" --> MR["3c. Parallel Map-Reduce<br/>(Up to 300 Chunks in Reading Order)"]
    FR --> PG["PostgreSQL 16 + pgvector<br/>(FORCE RLS + HNSW + GIN FTS)"]
    AL --> PG
    MR --> PG
    PG --> CR{"4. Pass 1 Confidence Gate"}
    CR -- "Low Score / Weak Coverage<br/>(Max 1 Retry)" --> CRR["Corrective RAG Retry<br/>(Keyword Rewrite + Wider top_k)"]
    CRR --> PG
    AL --> AQ["Idempotent Approval Queue<br/>(SHA-256 Hash · pending -> approved -> executed)"]
    CR -- "Confident" --> LLM["LiteLLM Proxy<br/>(max_tokens Cap + Router Failover)"]
    MR --> LLM
    LLM --> OG["5. Output Guard, Trajectory & SSE<br/>(Per-Step Latency + Verification Sheet)"]
    OG --> U
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the schema layout, RLS design, and system invariants.

## End-to-End Workflow (5 Stages)

### Stage 1 — Structure-Aware Ingestion, Chunking & Throttled Embeddings
- **Multi-format intake:** Parses `.pdf` (`%PDF-` magic-byte verification + optional scanned-PDF OCR fallback), `.docx` (`word/document.xml`), `.txt`, `.md`, `.csv`, `.json`, SSRF-checked JSON APIs, and public URLs.
- **Deduplication & version diffing:** SHA-256 content deduplication prevents duplicate uploads, and `replace=true` cleanly diffs and replaces stale chunks when a document is updated.
- **Structure-aware chunking:** Splits content into `1,400`-character chunks with `220`-character overlap (`min_break 75%`) while preserving `heading_path` metadata so citations keep full section context.
- **Throttled 768-dim embeddings:** Embeds in `15`-chunk batches with `4.0 s` inter-batch pacing, `45 s` timeout, strict `768`-dimension validation, up to `6` retries/backoff, and a `512`-entry / `1`-hour LRU+TTL single-query cache.

### Stage 2 — Security Gates, Guardrails & Upfront Adaptive Routing
- **Database-enforced isolation:** Runtime queries execute under a restricted non-superuser `NOBYPASSRLS` role with transaction-scoped `SET LOCAL app.current_tenant_id`, enforced by PostgreSQL `FORCE ROW LEVEL SECURITY`, separated from the migrations-only table-owner role.
- **Input & output guardrails:** Deterministic prompt-injection blocking (`SAFE_INPUT_REFUSAL`), Luhn credit-card + Aadhaar/PAN/SSN/API-key redaction, structured audit logging, and 1-retry output verification.
- **Adaptive pre-retrieval router (`router.py`):** Zero-LLM-latency classifier routes simple single-fact questions straight to **`fast_rag`** (1-pass Hybrid RRF + MMR with `include_tools=False` to keep prompt tokens lean) and routes multi-hop, comparative, broad-overview, live-URL, document-exploration, or CRM/action queries into **`agentic_loop`**.

### Stage 3 — Hybrid RRF + MMR, 4-Band Stratification & Deep Read
- **Hybrid RRF + MMR:** Combines `pgvector` HNSW cosine similarity with PostgreSQL full-text search via Reciprocal Rank Fusion (`k = 60`, `0.75` exact-hit floor) and Maximal Marginal Relevance (`lambda = 0.78`, `0.35` same-heading penalty).
- **Parallel 2–3 sub-query decomposition:** Splits compound and comparative (`X vs Y`) queries into `2–3` focused sub-queries, runs them concurrently via `asyncio.gather`, and deduplicates results.
- **4-band positional stratification:** Broad overview queries (`top_k >= 16`) sample across four positional bands so large documents are covered from start to finish.
- **Deep Read Map-Reduce:** Sweeps up to `300` chunks (`8` batches x `36k+` chars, concurrency `4`, `max_tokens = 1,400`/batch) in reading order and merges findings with impact-first synthesis.

### Stage 4 — Bounded 3-Step Tool Loop, Two-Way CRM & Idempotent Approvals
- **Strict allowlist & cap:** Static Pydantic v2 contracts (`extra="forbid"`) enforced per workspace under `HARD_MAX_TOOL_STEPS = 3`.
- **Read-only tools (auto-executed):** `search_knowledge_base`, `list_tenant_documents`, `read_document_section`, `fetch_public_webpage` (SSRF-hardened, `follow_redirects=False`, 2 MB cap), `crm_lookup_contact` (HubSpot v3 / custom adapter), `lookup_order_status`, and `generate_quote_draft`.
- **Write tools (Human Approval Queue):** `create_crm_deal`, `create_support_ticket`, `create_booking_request`, `submit_return_request`, and `trigger_client_webhook` (HMAC `X-AABE-Signature-256`) pause as `pending` and execute atomically (`pending -> approved -> executed`) bound to a SHA-256 argument hash so double-clicks or retries never duplicate external writes.

### Stage 5 — Capped 1-Retry Corrective RAG, Trajectory Logging & Research Desk UI
- **1-retry corrective RAG (`corrective.py`):** Grades Pass 1 similarity and top-3 keyword coverage; when weak, runs at most `1` corrective pass (`MAX_CORRECTIVE_RAG_RETRIES = 1`) with keyword rewrite + wider `top_k`.
- **Per-step trajectory logging (`trajectory.py`):** Persists `route`, `step_count`, `tool_step_count`, `corrective_retries`, and per-step `latency_ms` inside `messages.token_usage_json` and `messages.tool_calls_json`.
- **Research Desk UI & Widget:** Streams answers over SSE into the 3-pane Research Desk (`/console/`) showing route badges (`Fast RAG ✓` / `Agentic Loop ✓`), `Corrective Retry ✓`, per-step latencies, and click-to-verify verbatim excerpts in the side Verification Sheet, alongside a `~3.26 kB` gzipped Shadow DOM embeddable widget.

## Retrieval Benchmark

Offline benchmark (`python -m app.services.rag.benchmark` from `backend/`) comparing retrieval stages on exact-identifier and paraphrase queries:

| Retrieval Mode | Recall@1 | Recall@3 | MRR | Avg Rerank Latency |
| :--- | :---: | :---: | :---: | :---: |
| Vector-only | 0.00 | 1.00 | 0.33 | 0.001 ms |
| Hybrid RRF | 0.00 | 1.00 | 0.50 | 0.016 ms |
| Hybrid RRF + Reranker | 1.00 | 1.00 | 1.00 | 0.085 ms |

## Local Development

### Prerequisites
- Docker Desktop (or Docker Engine + Compose v2)
- Python 3.11+ (tested on 3.12 and 3.13)
- Node.js 20+
- An LLM API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or local Ollama)

### 1. Clone & Configure `.env`

**Windows (PowerShell):**
```powershell
git clone https://github.com/rishx/wisp.git
cd wisp
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
git clone https://github.com/rishx/wisp.git
cd wisp
cp .env.example .env
```

Set strong secrets for `POSTGRES_PASSWORD`, `AABE_OWNER_PASSWORD`, `AABE_APP_PASSWORD`, `LITELLM_DB_PASSWORD`, `VALKEY_PASSWORD`, `LITELLM_MASTER_KEY`, `LITELLM_SALT_KEY`, `JWT_SECRET_KEY`, `SECRETS_ENCRYPTION_KEY`, and your model API key.

*(Windows note: if port `5432` is reserved by Hyper-V/winnat, set `DATABASE_PORT=15432` and update the port in `MIGRATION_DATABASE_URL`.)*

### 2. Start Postgres, Valkey & LiteLLM

```bash
docker compose up -d postgres valkey litellm
docker compose ps
```

### 3. Run Migrations & Start Backend

**Windows (PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**macOS / Linux:**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 4. Build Widget & Launch Console

**Windows Quick Start (from repo root):**
```powershell
.\start-wisp.ps1
```

**Manual Frontend Build / Dev Server:**
```bash
cd widget && npm install && npm run build
cd ../console && npm install && npm run dev
```

Open `http://127.0.0.1:8000/console/` (or `http://localhost:15173/console/` during Vite dev).

### 5. Bootstrap Admin & Credential Rotation

Create the first operator via the UI or `POST /api/v1/auth/bootstrap` (locks permanently once the first operator exists):

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/auth/bootstrap -H "Content-Type: application/json" -d '{"email":"admin@wisp.example.com","password":"wisp123456","full_name":"Wisp Admin"}'
```

Local sign-in uses `admin@wisp.example.com` / `wisp123456` with Argon2id hashing (`app.core.security.hash_password`). Rotate credentials anytime after bootstrap by generating a new Argon2id hash and updating `operators.password_hash` via SQL `UPDATE`.

## Container Image Build

`backend/Dockerfile` builds a multi-stage image bundling the Research Desk Console, `~3.26 kB` Shadow DOM widget, and non-root FastAPI runtime:

```powershell
docker build -f backend/Dockerfile -t wisp-backend:local .
```

## Testing (120 Automated Tests)

The suite covers `106` fast unit tests (routing, decomposition, KB tools, corrective RAG, trajectory logging, CRM adapters, idempotent approvals, guardrails, SSRF) plus `14` live Docker Postgres/Valkey/LiteLLM integration tests (`FORCE RLS` isolation, pgvector HNSW, Hybrid RRF, rate limits, live tool loop):

```powershell
cd backend
ruff check app tests
pytest -m "not integration" -q
$env:AABE_RUN_INTEGRATION = "1"
pytest tests -v
Remove-Item Env:AABE_RUN_INTEGRATION
```

## License Stack

| Component | Technology | License |
| :--- | :--- | :--- |
| Backend API | FastAPI + Pydantic v2 + SQLAlchemy 2.0 | MIT |
| Database & Vectors | PostgreSQL 16 + pgvector 0.8.0 | PostgreSQL License |
| Cache & Rate Limiting | Valkey 8 | BSD-3-Clause |
| LLM Gateway | LiteLLM Proxy | MIT (core) |
| Frontend & Widget | React + Vite + TypeScript | MIT |

## Security, Contributing & License

- Security disclosures: [`SECURITY.md`](SECURITY.md)
- Contributing guide: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- License: **[MIT](LICENSE)**
