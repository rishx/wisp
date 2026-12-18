import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiRequest, streamSsePost } from "../api";
import type {
  AgentStepEvent,
  ChatTurnResult,
  DocumentRecord,
  RedTeamReport,
  TenantRecord,
  WidgetTokenPayload,
} from "../types";
import {
  AgentChatPanel,
  type BriefEntry,
  type InspectorSelection,
} from "./AgentChatPanel";

interface Props {
  onUnauthorized: () => void;
}

type DrawerMode = null | "sources" | "tools" | "new-workspace";

const TOOL_CATALOG: { id: string; label: string; gate: "Read" | "Approval" }[] = [
  { id: "search_knowledge_base", label: "Search Knowledge Base", gate: "Read" },
  { id: "fetch_public_webpage", label: "Fetch Public Webpage", gate: "Read" },
  { id: "lookup_order_status", label: "Order Status Lookup", gate: "Read" },
  { id: "generate_quote_draft", label: "Quote Calculator", gate: "Read" },
  { id: "create_support_ticket", label: "Support Ticket", gate: "Approval" },
  { id: "create_booking_request", label: "Booking Request", gate: "Approval" },
  { id: "submit_return_request", label: "Return Request", gate: "Approval" },
  { id: "create_crm_deal", label: "CRM Deal", gate: "Approval" },
  { id: "trigger_client_webhook", label: "Client Webhook", gate: "Approval" },
];

function highlightEvidence(excerpt: string, answer: string) {
  const answerTerms = new Set(
    (answer.toLowerCase().match(/[a-z0-9]{4,}/g) || []).filter(
      (w) => !["that", "this", "with", "from", "have", "your", "they", "will"].includes(w)
    )
  );
  if (answerTerms.size === 0) return excerpt;
  return excerpt.split(/(\b[A-Za-z0-9]{4,}\b)/g).map((token, idx) =>
    answerTerms.has(token.toLowerCase()) ? (
      <mark key={idx} className="desk-mark">
        {token}
      </mark>
    ) : (
      <span key={idx}>{token}</span>
    )
  );
}

export function TenantsView({ onUnauthorized }: Props) {
  const [tenants, setTenants] = useState<TenantRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [snippet, setSnippet] = useState<WidgetTokenPayload | null>(null);
  const [redTeam, setRedTeam] = useState<RedTeamReport | null>(null);
  const [redTeamLoading, setRedTeamLoading] = useState(false);

  // Editorial Research Desk state
  const [drawer, setDrawer] = useState<DrawerMode>(null);
  const [queryInput, setQueryInput] = useState("");
  const [deepRead, setDeepRead] = useState(false);
  const [loading, setLoading] = useState(false);
  const [convId, setConvId] = useState<string | null>(null);
  const [briefs, setBriefs] = useState<BriefEntry[]>([]);
  const [liveQuestion, setLiveQuestion] = useState("");
  const [liveSteps, setLiveSteps] = useState<AgentStepEvent[]>([]);
  const [liveDelta, setLiveDelta] = useState("");
  const [selection, setSelection] = useState<InspectorSelection | null>(null);
  const briefCounter = useRef(1);
  const askInputRef = useRef<HTMLTextAreaElement | null>(null);

  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Create Workspace form
  const [newName, setNewName] = useState("");
  const [newSlug, setNewSlug] = useState("");

  // Settings form
  const [editDomains, setEditDomains] = useState("");
  const [editPrompt, setEditPrompt] = useState("");
  const [editBudget, setEditBudget] = useState("10.00");
  const [editConfidence, setEditConfidence] = useState("0.35");
  const [editTopK, setEditTopK] = useState("8");

  // Ingestion forms
  const [replaceExisting, setReplaceExisting] = useState(true);
  const [urlInput, setUrlInput] = useState("");
  const [apiTitle, setApiTitle] = useState("");
  const [apiUrl, setApiUrl] = useState("");
  const [uploadingLabel, setUploadingLabel] = useState<string | null>(null);

  const selectedTenant = useMemo(
    () => tenants.find((t) => t.id === selectedId) || null,
    [tenants, selectedId]
  );

  const loadTenants = useCallback(async () => {
    setError(null);
    try {
      const list = await apiRequest<TenantRecord[]>(
        "/api/v1/tenants?include_inactive=false",
        {},
        onUnauthorized
      );
      setTenants(list);
      if (list.length > 0 && (!selectedId || !list.some((t) => t.id === selectedId))) {
        setSelectedId(list[0].id);
      } else if (list.length === 0) {
        setSelectedId(null);
        setDrawer("new-workspace");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load workspaces.");
    }
  }, [onUnauthorized, selectedId]);

  useEffect(() => {
    void loadTenants();
  }, [loadTenants]);

  const loadDocs = useCallback(
    async (tenantId: string) => {
      try {
        const list = await apiRequest<DocumentRecord[]>(
          `/api/v1/tenants/${tenantId}/documents`,
          {},
          onUnauthorized
        );
        setDocs(list);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load documents.");
      }
    },
    [onUnauthorized]
  );

  useEffect(() => {
    if (!selectedTenant) return;
    setEditDomains(selectedTenant.allowed_domains.join(", "));
    setEditPrompt(selectedTenant.system_prompt_overrides || "");
    setEditBudget(String(selectedTenant.monthly_llm_budget_usd));
    setEditConfidence(String(selectedTenant.confidence_threshold ?? 0.35));
    setEditTopK(String(selectedTenant.bot_config_json?.retrieval_top_k ?? 5));
    setSnippet(null);
    setRedTeam(null);
    setBriefs([]);
    setConvId(null);
    setSelection(null);
    briefCounter.current = 1;
    void loadDocs(selectedTenant.id);
  }, [selectedTenant, loadDocs]);

  async function handleAsk(e: FormEvent) {
    e.preventDefault();
    const msg = queryInput.trim();
    if (!selectedTenant || !msg || loading) return;
    setQueryInput("");
    if (askInputRef.current) askInputRef.current.style.height = "auto";
    setError(null);
    setDrawer(null);
    setLiveQuestion(msg);
    setLiveSteps([]);
    setLiveDelta("");
    setLoading(true);

    try {
      const stepsAcc: AgentStepEvent[] = [];
      let textAcc = "";
      const done = await streamSsePost<ChatTurnResult>(
        `/api/v1/tenants/${selectedTenant.id}/chat/stream`,
        { text: msg, conversation_id: convId, deep_read: deepRead },
        {
          onStep: (step) => {
            stepsAcc.push(step as AgentStepEvent);
            setLiveSteps([...stepsAcc]);
          },
          onToken: (delta) => {
            textAcc += delta;
            setLiveDelta(textAcc);
          },
        },
        onUnauthorized
      );
      if (done) {
        const id = briefCounter.current++;
        const evidenceList = done.evidence || [];
        const stepsList = done.agent_steps || stepsAcc;
        setConvId(done.conversation_id);
        const newBrief: BriefEntry = {
          id,
          question: msg,
          answer: done.answer,
          citations: done.citations || [],
          evidence: evidenceList,
          agentSteps: stepsList,
          groundedness: done.groundedness_score ?? null,
          confidence: done.confidence_score ?? 0,
          latencyMs: done.latency_ms ?? null,
        };
        setBriefs((prev) => [...prev, newBrief]);
        if (evidenceList.length > 0) {
          setSelection({
            briefId: id,
            chunks: evidenceList,
            selectedIndex: 0,
            answer: done.answer,
            steps: stepsList,
          });
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setLiveQuestion("");
      setLiveSteps([]);
      setLiveDelta("");
      setLoading(false);
    }
  }

  async function handleCreateWorkspace(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setNotice(null);
    try {
      const created = await apiRequest<TenantRecord>(
        "/api/v1/tenants",
        {
          method: "POST",
          body: JSON.stringify({
            name: newName.trim(),
            slug: newSlug.trim().toLowerCase(),
            bot_preset: "09_agentic_automation",
          }),
        },
        onUnauthorized
      );
      setNewName("");
      setNewSlug("");
      setDrawer(null);
      setNotice(`Created workspace "${created.name}".`);
      await loadTenants();
      setSelectedId(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create workspace.");
    }
  }

  async function handleDeleteWorkspace() {
    if (!selectedTenant) return;
    if (
      !window.confirm(
        `Permanently delete workspace "${selectedTenant.name}" and all its documents?`
      )
    ) {
      return;
    }
    setError(null);
    setNotice(null);
    try {
      await apiRequest<void>(
        `/api/v1/tenants/${selectedTenant.id}?hard_delete=true`,
        { method: "DELETE" },
        onUnauthorized
      );
      setNotice(`Deleted workspace "${selectedTenant.name}".`);
      setSelectedId(null);
      setDrawer(null);
      await loadTenants();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete workspace.");
    }
  }

  async function handleToggleTool(toolId: string) {
    if (!selectedTenant) return;
    setError(null);
    const current = selectedTenant.bot_config_json.allowed_tools || [];
    const nextTools = current.includes(toolId)
      ? current.filter((t) => t !== toolId)
      : [...current, toolId];
    try {
      await apiRequest<TenantRecord>(
        `/api/v1/tenants/${selectedTenant.id}`,
        {
          method: "PATCH",
          body: JSON.stringify({
            bot_config_json: {
              ...selectedTenant.bot_config_json,
              capabilities: {
                ...selectedTenant.bot_config_json.capabilities,
                agentic_tools: nextTools.length > 0,
              },
              allowed_tools: nextTools,
              max_tool_steps_per_turn: nextTools.length > 0 ? 3 : 0,
            },
          }),
        },
        onUnauthorized
      );
      await loadTenants();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update tool allowlist.");
    }
  }

  async function handleSaveSettings(e: FormEvent) {
    e.preventDefault();
    if (!selectedTenant) return;
    setError(null);
    setNotice(null);
    try {
      const domains = editDomains
        .split(",")
        .map((x) => x.trim())
        .filter(Boolean);
      await apiRequest<TenantRecord>(
        `/api/v1/tenants/${selectedTenant.id}`,
        {
          method: "PATCH",
          body: JSON.stringify({
            allowed_domains: domains,
            system_prompt_overrides: editPrompt,
            monthly_llm_budget_usd: editBudget,
            confidence_threshold: Math.min(1, Math.max(0, Number(editConfidence) || 0.35)),
            bot_config_json: {
              ...selectedTenant.bot_config_json,
              retrieval_top_k: Math.min(20, Math.max(1, Math.round(Number(editTopK) || 5))),
            },
          }),
        },
        onUnauthorized
      );
      setNotice("Saved workspace settings.");
      await loadTenants();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings.");
    }
  }

  async function handleFileUpload(file: File | null) {
    if (!selectedTenant || !file) return;
    setError(null);
    setNotice(null);
    setUploadingLabel(`Indexing "${file.name}"…`);
    try {
      const form = new FormData();
      form.append("file", file);
      const q = replaceExisting ? "?replace=true" : "";
      await apiRequest<DocumentRecord>(
        `/api/v1/tenants/${selectedTenant.id}/documents/upload${q}`,
        { method: "POST", body: form },
        onUnauthorized
      );
      setNotice(`Indexed "${file.name}".`);
      await loadDocs(selectedTenant.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "File upload failed.");
    } finally {
      setUploadingLabel(null);
    }
  }

  async function handleUrlIngest(e: FormEvent) {
    e.preventDefault();
    if (!selectedTenant || !urlInput.trim()) return;
    setError(null);
    setNotice(null);
    setUploadingLabel("Indexing URL…");
    try {
      await apiRequest<DocumentRecord>(
        `/api/v1/tenants/${selectedTenant.id}/documents/url`,
        { method: "POST", body: JSON.stringify({ url: urlInput.trim() }) },
        onUnauthorized
      );
      setUrlInput("");
      setNotice("Public URL indexed.");
      await loadDocs(selectedTenant.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "URL ingestion failed.");
    } finally {
      setUploadingLabel(null);
    }
  }

  async function handleApiIngest(e: FormEvent) {
    e.preventDefault();
    if (!selectedTenant || !apiUrl.trim() || !apiTitle.trim()) return;
    setError(null);
    setNotice(null);
    setUploadingLabel("Indexing JSON API…");
    try {
      await apiRequest<DocumentRecord>(
        `/api/v1/tenants/${selectedTenant.id}/documents/api-source`,
        {
          method: "POST",
          body: JSON.stringify({ title: apiTitle.trim(), url: apiUrl.trim() }),
        },
        onUnauthorized
      );
      setApiTitle("");
      setApiUrl("");
      setNotice("JSON API source indexed.");
      await loadDocs(selectedTenant.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "API source ingestion failed.");
    } finally {
      setUploadingLabel(null);
    }
  }

  async function handleDeleteDoc(docId: string) {
    if (!selectedTenant) return;
    setError(null);
    try {
      await apiRequest<void>(
        `/api/v1/tenants/${selectedTenant.id}/documents/${docId}`,
        { method: "DELETE" },
        onUnauthorized
      );
      await loadDocs(selectedTenant.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete document.");
    }
  }

  async function handleRunRedTeam() {
    if (!selectedTenant) return;
    setError(null);
    setRedTeamLoading(true);
    try {
      const report = await apiRequest<RedTeamReport>(
        `/api/v1/tenants/${selectedTenant.id}/chat/redteam`,
        { method: "POST" },
        onUnauthorized
      );
      setRedTeam(report);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Red-Team check failed.");
    } finally {
      setRedTeamLoading(false);
    }
  }

  async function handleMintSnippet() {
    if (!selectedTenant) return;
    setError(null);
    try {
      const data = await apiRequest<WidgetTokenPayload>(
        `/api/v1/tenants/${selectedTenant.id}/widget-token`,
        { method: "POST" },
        onUnauthorized
      );
      setSnippet(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to generate embed snippet.");
    }
  }

  const activeChunk =
    selection && selection.chunks.length > 0
      ? selection.chunks[selection.selectedIndex] || selection.chunks[0]
      : null;
  const activeToolCount = (selectedTenant?.bot_config_json?.allowed_tools || []).length;

  return (
    <section className="desk-shell">
      {/* Floating Top Command Bar (No Left Sidebar!) */}
      <div className="desk-command-bar">
        <div className="desk-ws-group">
          <span className="desk-mono muted small">Workspace:</span>
          <select
            className="desk-ws-select"
            value={selectedId || ""}
            onChange={(e) => setSelectedId(e.target.value)}
            aria-label="Select workspace"
          >
            {tenants.length === 0 && <option value="">No workspaces</option>}
            {tenants.map((t) => (
              <option key={t.id} value={t.id}>
                {t.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            className={`desk-cmd-btn ${drawer === "new-workspace" ? "active" : ""}`}
            onClick={() => setDrawer(drawer === "new-workspace" ? null : "new-workspace")}
            title="New Workspace"
          >
            +
          </button>
        </div>

        <div className="desk-spacer" style={{ flex: 1 }} />

        <div className="row gap-sm">
          <button
            type="button"
            className={`desk-cmd-btn ${drawer === "sources" ? "active" : ""}`}
            onClick={() => setDrawer(drawer === "sources" ? null : "sources")}
            disabled={!selectedTenant}
          >
            Sources ({docs.length})
          </button>
          <button
            type="button"
            className={`desk-cmd-btn ${drawer === "tools" ? "active" : ""}`}
            onClick={() => setDrawer(drawer === "tools" ? null : "tools")}
            disabled={!selectedTenant}
          >
            Tools ({activeToolCount})
          </button>
        </div>
      </div>

      {error && <div className="alert error">{error}</div>}
      {notice && <div className="alert success">{notice}</div>}

      {/* Popover Drawers triggered from the Command Bar */}
      {drawer === "new-workspace" && (
        <div className="desk-drawer-panel">
          <div className="row between" style={{ marginBottom: 10 }}>
            <strong className="desk-serif" style={{ fontSize: 18 }}>
              New Research Workspace
            </strong>
            <button type="button" className="desk-ghost-btn" onClick={() => setDrawer(null)}>
              Close
            </button>
          </div>
          <form className="row gap-sm" style={{ flexWrap: "wrap" }} onSubmit={(e) => void handleCreateWorkspace(e)}>
            <input
              className="flex-1"
              placeholder="Workspace Name"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              required
            />
            <input
              className="flex-1"
              placeholder="workspace-slug"
              value={newSlug}
              onChange={(e) => setNewSlug(e.target.value)}
              required
            />
            <button className="btn primary" type="submit">
              Create Workspace
            </button>
          </form>
        </div>
      )}

      {drawer === "sources" && selectedTenant && (
        <div className="desk-drawer-panel stack-sm">
          <div className="row between">
            <strong className="desk-serif" style={{ fontSize: 18 }}>
              Indexed Sources ({docs.length})
            </strong>
            <div className="row gap-sm">
              {uploadingLabel && <span className="badge">{uploadingLabel}</span>}
              <button type="button" className="desk-ghost-btn" onClick={() => setDrawer(null)}>
                Close
              </button>
            </div>
          </div>

          <div className="desk-drawer-grid">
            <div className="stack-sm">
              <label className="upload-drop">
                <input
                  type="file"
                  accept=".pdf,.docx,.txt,.md,.csv,.json"
                  onChange={(e) => void handleFileUpload(e.target.files?.[0] || null)}
                  disabled={Boolean(uploadingLabel)}
                />
                <span>Upload PDF, DOCX, TXT, MD, CSV, or JSON</span>
              </label>
              <label className="cap-toggle small">
                <input
                  type="checkbox"
                  checked={replaceExisting}
                  onChange={(e) => setReplaceExisting(e.target.checked)}
                />
                Replace existing version (diff &amp; swap stale chunks)
              </label>
              <form className="row gap-sm" onSubmit={(e) => void handleUrlIngest(e)}>
                <input
                  className="flex-1"
                  placeholder="https://example.com/docs"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  disabled={Boolean(uploadingLabel)}
                />
                <button
                  className="btn secondary small"
                  type="submit"
                  disabled={Boolean(uploadingLabel) || !urlInput.trim()}
                >
                  Index URL
                </button>
              </form>
              <form className="row gap-sm" onSubmit={(e) => void handleApiIngest(e)}>
                <input
                  placeholder="API Title"
                  value={apiTitle}
                  onChange={(e) => setApiTitle(e.target.value)}
                  disabled={Boolean(uploadingLabel)}
                />
                <input
                  className="flex-1"
                  placeholder="https://api.example.com/data.json"
                  value={apiUrl}
                  onChange={(e) => setApiUrl(e.target.value)}
                  disabled={Boolean(uploadingLabel)}
                />
                <button
                  className="btn secondary small"
                  type="submit"
                  disabled={Boolean(uploadingLabel) || !apiUrl.trim() || !apiTitle.trim()}
                >
                  Index API
                </button>
              </form>
            </div>

            <div className="doc-list">
              {docs.length === 0 ? (
                <div className="muted small">No sources indexed yet.</div>
              ) : (
                docs.map((d) => (
                  <div key={d.id} className="doc-row row between">
                    <div style={{ minWidth: 0 }}>
                      <div className="doc-title">{d.title}</div>
                      <div className="desk-mono muted small">
                        {d.source_type.toUpperCase()} · {d.chunk_count} CHUNKS · {d.status}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="btn danger small"
                      onClick={() => void handleDeleteDoc(d.id)}
                    >
                      Delete
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {drawer === "tools" && selectedTenant && (
        <div className="desk-drawer-panel stack-sm">
          <div className="row between">
            <strong className="desk-serif" style={{ fontSize: 18 }}>
              Allowlisted Tools, Red-Team &amp; Workspace Settings
            </strong>
            <button type="button" className="desk-ghost-btn" onClick={() => setDrawer(null)}>
              Close
            </button>
          </div>

          <div className="desk-drawer-grid">
            <div className="stack-sm">
              <div className="desk-mono muted small">ALLOWLISTED TOOLS (MAX 3 STEPS/TURN)</div>
              <div className="stack-xs">
                {TOOL_CATALOG.map((tool) => {
                  const active = (selectedTenant.bot_config_json.allowed_tools || []).includes(
                    tool.id
                  );
                  return (
                    <label key={tool.id} className="cap-toggle tool-row">
                      <input
                        type="checkbox"
                        checked={active}
                        onChange={() => void handleToggleTool(tool.id)}
                      />
                      <span className="flex-1">{tool.label}</span>
                      <span className="meta-pill">{tool.gate}</span>
                    </label>
                  );
                })}
              </div>

              <button
                type="button"
                className="btn secondary"
                onClick={() => void handleRunRedTeam()}
                disabled={redTeamLoading}
              >
                {redTeamLoading ? "Running checks…" : "Run Red-Team & Readiness Check"}
              </button>

              {redTeam && (
                <div className="redteam-box stack-xs">
                  <div className="row between">
                    <strong>
                      Readiness: {redTeam.readiness_score}% ({redTeam.passed_count}/
                      {redTeam.total_checks})
                    </strong>
                    <span className={`status-pill ${redTeam.ready ? "approved" : "pending"}`}>
                      {redTeam.ready ? "READY" : "CHECK"}
                    </span>
                  </div>
                  {redTeam.checks.map((c) => (
                    <div key={c.check_id} className="small">
                      <strong className={c.passed ? "text-ok" : "text-err"}>
                        {c.passed ? "PASS" : "FAIL"}
                      </strong>{" "}
                      {c.check_id} — <span className="muted">{c.detail}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="stack-sm">
              <div className="desk-mono muted small">WORKSPACE SETTINGS &amp; WIDGET</div>
              <form className="stack-sm" onSubmit={(e) => void handleSaveSettings(e)}>
                <label className="field">
                  Allowed Widget Domains
                  <input value={editDomains} onChange={(e) => setEditDomains(e.target.value)} />
                </label>
                <label className="field">
                  Custom System Instructions
                  <textarea
                    rows={3}
                    value={editPrompt}
                    onChange={(e) => setEditPrompt(e.target.value)}
                  />
                </label>
                <div className="row gap-sm">
                  <label className="field flex-1">
                    Confidence Gate
                    <input
                      value={editConfidence}
                      onChange={(e) => setEditConfidence(e.target.value)}
                    />
                  </label>
                  <label className="field flex-1">
                    Top-K Chunks
                    <input value={editTopK} onChange={(e) => setEditTopK(e.target.value)} />
                  </label>
                  <label className="field flex-1">
                    Budget (USD)
                    <input value={editBudget} onChange={(e) => setEditBudget(e.target.value)} />
                  </label>
                </div>
                <div className="row between" style={{ flexWrap: "wrap", gap: 8 }}>
                  <div className="row gap-sm">
                    <button className="btn primary small" type="submit">
                      Save Settings
                    </button>
                    <button
                      className="btn secondary small"
                      type="button"
                      onClick={() => void handleMintSnippet()}
                    >
                      Widget Snippet
                    </button>
                  </div>
                  <button
                    className="btn danger small"
                    type="button"
                    onClick={() => void handleDeleteWorkspace()}
                  >
                    Delete Workspace
                  </button>
                </div>
              </form>
              {snippet && <pre className="json-preview">{snippet.embed_snippet}</pre>}
            </div>
          </div>
        </div>
      )}

      {/* 2-Column Editorial Research Canvas + Right Verification Sheet */}
      {selectedTenant && (
        <div className="desk-grid">
          <div className="desk-main-col">
          <AgentChatPanel
            tenantName={selectedTenant.name}
            briefs={briefs}
            loading={loading}
            liveQuestion={liveQuestion}
            liveSteps={liveSteps}
            liveDelta={liveDelta}
            activeSelection={selection}
            onSelectCitation={setSelection}
            onClearSession={() => {
              setBriefs([]);
              setConvId(null);
              setSelection(null);
              briefCounter.current = 1;
            }}
          />

          <form className="desk-composer-dock" onSubmit={(e) => void handleAsk(e)}>
            <textarea
              ref={askInputRef}
              className="desk-composer-textarea"
              rows={2}
              placeholder={`Ask ${selectedTenant.name}…`}
              value={queryInput}
              onChange={(e) => {
                setQueryInput(e.target.value);
                e.currentTarget.style.height = "auto";
                e.currentTarget.style.height = `${Math.min(e.currentTarget.scrollHeight, 220)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  if (!loading && queryInput.trim()) {
                    void handleAsk(e as unknown as FormEvent);
                  }
                }
              }}
              disabled={loading}
            />
            <div className="desk-composer-bar">
              <button
                type="button"
                className={`desk-cmd-btn ${deepRead ? "active" : ""}`}
                onClick={() => setDeepRead((v) => !v)}
                disabled={loading}
                title="Deep Read (Map-Reduce): scan 100% of large documents across parallel slices"
              >
                {deepRead ? "Deep Read: ON" : "Deep Read"}
              </button>
              <button
                className="btn primary small"
                type="submit"
                disabled={loading || !queryInput.trim()}
              >
                {loading ? "Thinking…" : "Ask"}
              </button>
            </div>
          </form>
          </div>

          <aside className="desk-verification-sheet">
            <div className="desk-sheet-top">
              <span className="desk-mono">
                VERIFICATION SHEET{" "}
                {selection ? `· SOURCE [${selection.selectedIndex + 1}]` : ""}
              </span>
            </div>

            {!activeChunk ? (
              <div className="muted small" style={{ padding: "18px 0", lineHeight: 1.6 }}>
                Click any numbered source citation inside a brief to inspect the exact verbatim
                passage with amber term highlighting here.
              </div>
            ) : (
              <div className="stack-sm">
                <div className="row gap-sm" style={{ flexWrap: "wrap" }}>
                  {selection?.chunks.map((c, idx) => (
                    <button
                      key={idx}
                      type="button"
                      className={`desk-cite-tag ${idx === selection.selectedIndex ? "active" : ""}`}
                      onClick={() => setSelection({ ...selection, selectedIndex: idx })}
                    >
                      [{idx + 1}] {Math.round(c.similarity * 100)}%
                    </button>
                  ))}
                </div>

                <div>
                  <h3 className="desk-sheet-title">{activeChunk.document_title}</h3>
                  <div className="desk-mono muted small" style={{ marginTop: 4 }}>
                    {activeChunk.heading_path ? `${activeChunk.heading_path} · ` : ""}
                    {activeChunk.page ? `PAGE ${activeChunk.page} · ` : ""}
                    MATCH FIDELITY {Math.round(activeChunk.similarity * 100)}%
                  </div>
                </div>

                <div className="desk-passage-box">
                  {highlightEvidence(activeChunk.excerpt, selection?.answer || "")}
                </div>

                <div className="desk-mono muted small" style={{ wordBreak: "break-all" }}>
                  URI // {activeChunk.source_uri}
                </div>

                <div className="desk-verified-note">
                  Verified verbatim excerpt from indexed chunk #{(selection?.selectedIndex || 0) + 1}.
                </div>
              </div>
            )}
          </aside>
        </div>
      )}
    </section>
  );
}
