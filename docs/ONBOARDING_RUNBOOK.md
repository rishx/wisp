# Wisp Local Startup & Workspace Onboarding Runbook

## 1. Local Windows Startup (`D:\Chatbot\aabe`)
1. Copy `.env.example` to `.env` and populate secrets (`POSTGRES_PASSWORD`, `AABE_OWNER_PASSWORD`, `AABE_APP_PASSWORD`, `LITELLM_DB_PASSWORD`, `VALKEY_PASSWORD`, `LITELLM_MASTER_KEY`, `LITELLM_SALT_KEY`, `JWT_SECRET_KEY`, `SECRETS_ENCRYPTION_KEY`, and `GEMINI_API_KEY` or `OPENAI_API_KEY`).
2. Start infrastructure (`postgres`, `valkey`, `litellm`), apply Alembic migrations as `aabe_owner`, and launch FastAPI + Research Desk UI via `.\start-wisp.ps1`.
3. Open `http://127.0.0.1:8000/console/`.

## 2. First Admin Bootstrap & Credential Rotation
- Bootstrap the initial operator once (endpoint locks permanently after the first operator is created):
  `POST http://127.0.0.1:8000/api/v1/auth/bootstrap`
- Local development default account: `admin@wisp.example.com` / `wisp123456` (Argon2id hashed via `app.core.security.hash_password`).
- To rotate the operator password after bootstrap, generate a new Argon2id hash with `app.core.security.hash_password` and run `UPDATE operators SET password_hash = '<hash>' WHERE email = 'admin@wisp.example.com';` against the `aabe` database.

## 3. Workspace Setup Checklist
1. **Create Workspace (Console -> Workspaces):** Enter a workspace name, slug, and select one of the YAML presets (`presets/*.yaml`).
2. **Set Guardrails & Domain Allowlist:** Configure `allowed_domains` (exact website hostnames for the widget), `confidence_threshold`, `retrieval_top_k`, allowlisted tools (`HARD_MAX_TOOL_STEPS = 3`), and monthly LLM budget cap.
3. **Ingest Knowledge:** Upload `.pdf` (magic-byte verified with optional scanned-PDF OCR fallback), `.docx`, `.txt`, `.md`, `.csv`, or `.json` files (with `replace=true` version diffing), or ingest SSRF-checked JSON APIs and public URLs.
4. **Verify in Research Desk:** Run grounded factual queries, Deep Read sweeps (up to 300 chunks), live URL grounding, off-topic refusals, and prompt-injection tests, inspecting citations in the side Verification Sheet.
5. **Embed Widget & Monitor Queue:** Copy the `~3.3 kB` Shadow DOM `<script>` tag from **Embed Widget**, review pending write actions in **Approvals**, and manage kill switches in **System & Safety**.
