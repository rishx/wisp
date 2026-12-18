import { type ReactNode, useEffect, useState } from "react";
import type { AgentStepEvent, EvidenceChunk } from "../types";

export interface BriefEntry {
  id: number;
  question: string;
  answer: string;
  citations: string[];
  evidence: EvidenceChunk[];
  agentSteps: AgentStepEvent[];
  groundedness: number | null;
  confidence: number;
  latencyMs: number | null;
}

export interface InspectorSelection {
  briefId: number;
  chunks: EvidenceChunk[];
  selectedIndex: number;
  answer: string;
  steps: AgentStepEvent[];
}

interface Props {
  tenantName: string;
  briefs: BriefEntry[];
  loading: boolean;
  liveQuestion: string;
  liveSteps: AgentStepEvent[];
  liveDelta: string;
  activeSelection: InspectorSelection | null;
  onSelectCitation: (selection: InspectorSelection) => void;
  onClearSession: () => void;
}

function renderInlineBold(text: string) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) =>
    part.startsWith("**") && part.endsWith("**") && part.length > 4 ? (
      <strong key={i}>{part.slice(2, -2)}</strong>
    ) : (
      <span key={i}>{part}</span>
    )
  );
}

function renderRichText(text: string) {
  const clean = text.replace(/\s*\[Source:[^\]]+\]/g, "").trim();
  const lines = clean.split(/\r?\n/);
  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  let keyIdx = 0;

  const flushBullets = () => {
    if (bullets.length === 0) return;
    blocks.push(
      <ul key={`ul-${keyIdx++}`} style={{ margin: "0.5rem 0 0.75rem 1.25rem", padding: 0 }}>
        {bullets.map((item, idx) => (
          <li key={idx} style={{ marginBottom: "0.35rem", lineHeight: 1.55 }}>
            {renderInlineBold(item)}
          </li>
        ))}
      </ul>
    );
    bullets = [];
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushBullets();
      continue;
    }
    const bulletMatch = line.match(/^(?:[-*•]|\d+\.)\s+(.*)$/);
    if (bulletMatch) {
      bullets.push(bulletMatch[1]);
      continue;
    }
    flushBullets();
    const headingMatch = line.match(/^#{1,4}\s+(.*)$/);
    if (headingMatch) {
      blocks.push(
        <p key={`h-${keyIdx++}`} style={{ margin: "0.75rem 0 0.25rem", fontWeight: 600 }}>
          {renderInlineBold(headingMatch[1])}
        </p>
      );
      continue;
    }
    blocks.push(
      <p key={`p-${keyIdx++}`} style={{ margin: "0 0 0.55rem", lineHeight: 1.65 }}>
        {renderInlineBold(line)}
      </p>
    );
  }
  flushBullets();

  return <div className="desk-prose">{blocks}</div>;
}

function formatStepLatency(ms: unknown): string {
  if (typeof ms !== "number") return "";
  const formatted = ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
  return ` · ${formatted}`;
}

export function formatStepLabel(s: AgentStepEvent): string {
  const lat = formatStepLatency(s.latency_ms);
  if (s.step === "route_query") {
    const routeLabel = s.route === "agentic_loop" ? "Agentic Loop" : "Fast RAG";
    const reasons = Array.isArray(s.reasons) && s.reasons.length > 0 ? ` (${s.reasons.join(", ")})` : "";
    return `Adaptive route: ${routeLabel}${reasons}`;
  }
  if (s.step === "deep_read_load") {
    return `Deep Read: loaded ${s.chunks_loaded ?? 0} chunks in reading order${lat}`;
  }
  if (s.step === "map_batches") {
    return `Map phase: extracted facts across ${s.batches_with_hits ?? 0}/${s.batches_total ?? 0} slices${lat}`;
  }
  if (s.step === "reduce_synthesize") {
    const g =
      typeof s.groundedness_score === "number"
        ? ` · ${Math.round(s.groundedness_score * 100)}% grounded`
        : "";
    return `Reduce synthesis: merged all slices (${s.citations_count ?? 0} citations${g})${lat}`;
  }
  if (s.step === "plan_broad_coverage") {
    const bands = typeof s.stratified_bands === "number" ? s.stratified_bands : 4;
    const topK = typeof s.effective_top_k === "number" ? s.effective_top_k : 16;
    return `Broad coverage: ${topK} chunks across ${bands} document bands${lat}`;
  }
  if (s.step === "plan_decompose" && Array.isArray(s.sub_queries)) {
    return `Decomposed query into ${s.sub_queries.length} sub-queries`;
  }
  if (s.step === "retrieve") {
    const sim =
      typeof s.top_similarity === "number" ? `${Math.round(s.top_similarity * 100)}%` : "—";
    return `Hybrid retrieve: ${s.chunks_found ?? 0} chunks (top ${sim})${lat}`;
  }
  if (s.step === "corrective_rag_retry") {
    const reason = s.reason ? ` (${s.reason})` : "";
    const topK = typeof s.wider_top_k === "number" ? ` · top_k=${s.wider_top_k}` : "";
    return `Corrective retry #${s.retry_count ?? 1}${reason}: "${s.rewritten_query || ""}"${topK} (${s.chunks_found ?? 0} chunks)${lat}`;
  }
  if (s.step === "query_rewrite_retrieve") {
    return `Low-evidence rewrite: "${s.rewritten_query || ""}" (${s.chunks_found ?? 0} chunks)${lat}`;
  }
  if (s.step === "tool_call") {
    const extra = s.chunks_added ? ` (+${s.chunks_added} chunks)` : "";
    return `Tool: ${s.tool_name || "unknown"} → ${s.status || "done"}${extra}${lat}`;
  }
  if (s.step === "synthesize") {
    return `Synthesized grounded reply${lat}`;
  }
  return `${s.step}${s.status ? ` (${s.status})` : ""}${lat}`;
}

function hasStep(steps: AgentStepEvent[], names: string[]): boolean {
  return steps.some((s) => names.includes(s.step));
}

function formatLatency(ms: number | null): string {
  if (typeof ms !== "number") return "—";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${ms}ms`;
}

export function AgentChatPanel({
  tenantName,
  briefs,
  loading,
  liveQuestion,
  liveSteps,
  liveDelta,
  activeSelection,
  onSelectCitation,
  onClearSession,
}: Props) {
  const [expandedBriefId, setExpandedBriefId] = useState<number | null>(null);

  useEffect(() => {
    if (briefs.length > 0) {
      setExpandedBriefId(briefs[briefs.length - 1].id);
    } else {
      setExpandedBriefId(null);
    }
  }, [briefs]);

  const orderedBriefs = [...briefs].reverse();

  return (
    <div className="desk-main-col">
      <div className="desk-section-head">
        <span className="desk-eyebrow">EDITORIAL RESEARCH DESK</span>
        <div className="row gap-sm">
          <span className="desk-mono muted">
            WORKSPACE // {tenantName.toUpperCase()}
          </span>
          {briefs.length > 0 && (
            <button type="button" className="desk-ghost-btn" onClick={onClearSession}>
              Clear
            </button>
          )}
        </div>
      </div>

      {loading && (
        <article className="desk-brief-card active">
          <h2 className="desk-brief-title">{liveQuestion}</h2>
          <div className="desk-pipeline-bar">
            <span className={`desk-stage ${hasStep(liveSteps, ["plan_decompose", "input_guard"]) ? "done" : "running"}`}>
              Decompose
            </span>
            <span className="desk-stage-line" />
            <span className={`desk-stage ${hasStep(liveSteps, ["retrieve"]) ? "done" : "running"}`}>
              Hybrid RRF
            </span>
            <span className="desk-stage-line" />
            <span className={`desk-stage ${hasStep(liveSteps, ["query_rewrite_retrieve", "tool_call", "synthesize"]) ? "done" : ""}`}>
              Rerank &amp; Verify
            </span>
            <span className="desk-stage-line" />
            <span className="desk-grounded-pill running">● Running…</span>
          </div>
          {liveDelta ? (
            renderRichText(liveDelta)
          ) : (
            <div className="desk-mono muted" style={{ padding: "8px 0" }}>
              {liveSteps.length > 0
                ? formatStepLabel(liveSteps[liveSteps.length - 1])
                : "Running hybrid retrieval and verification…"}
            </div>
          )}
        </article>
      )}

      {briefs.length === 0 && !loading && (
        <div className="desk-empty-card">
          <h2 className="desk-brief-title" style={{ marginBottom: 8 }}>
            Ask your documents or paste a link.
          </h2>
          <p className="muted" style={{ maxWidth: 540, lineHeight: 1.6, margin: 0 }}>
            Type a question below to search your indexed sources, or toggle Deep Read to sweep an
            entire large file. Click any citation to inspect the exact passage.
          </p>
        </div>
      )}

      {orderedBriefs.map((brief) => {
        const isOpen = expandedBriefId === brief.id;
        const groundedPct =
          typeof brief.groundedness === "number" ? Math.round(brief.groundedness * 100) : null;
        const recallPct = Math.round(brief.confidence * 100);
        const routeStep = brief.agentSteps.find((s) => s.step === "route_query");
        const routeBadge =
          routeStep?.route === "agentic_loop"
            ? "Agentic Loop ✓"
            : routeStep?.route === "fast_rag"
              ? "Fast RAG ✓"
              : null;
        const routeSummaryTag =
          routeStep?.route === "agentic_loop"
            ? "AGENTIC LOOP · "
            : routeStep?.route === "fast_rag"
              ? "FAST RAG · "
              : "";
        const didDecompose = hasStep(brief.agentSteps, ["plan_decompose"]);
        const didRewrite = hasStep(brief.agentSteps, [
          "query_rewrite_retrieve",
          "corrective_rag_retry",
        ]);

        if (!isOpen) {
          return (
            <button
              key={brief.id}
              type="button"
              className="desk-collapsed-brief"
              onClick={() => {
                setExpandedBriefId(brief.id);
                if (brief.evidence.length > 0) {
                  onSelectCitation({
                    briefId: brief.id,
                    chunks: brief.evidence,
                    selectedIndex: 0,
                    answer: brief.answer,
                    steps: brief.agentSteps,
                  });
                }
              }}
            >
              <div className="row gap-sm" style={{ minWidth: 0 }}>
                <span className="desk-mono muted">#{String(brief.id).padStart(2, "0")}</span>
                <span className="desk-collapsed-title">{brief.question}</span>
              </div>
              <div className="desk-mono muted small">
                {groundedPct !== null ? `GROUNDED ${groundedPct}% · ` : ""}
                {brief.evidence.length} SOURCES · {formatLatency(brief.latencyMs)} ▾
              </div>
            </button>
          );
        }

        return (
          <article key={brief.id} className="desk-brief-card active">
            <h2 className="desk-brief-title">{brief.question}</h2>

            <div className="desk-pipeline-bar">
              <span className="desk-stage done">
                {routeBadge ?? (didDecompose ? "Decompose ✓" : "Guard ✓")}
              </span>
              <span className="desk-stage-line" />
              <span className="desk-stage done">
                {didDecompose ? "Parallel RRF ✓" : "Hybrid RRF ✓"}
              </span>
              <span className="desk-stage-line" />
              <span className="desk-stage done">
                {didRewrite ? "Corrective Retry ✓" : "Rerank ✓"}
              </span>
              <span className="desk-stage-line active" />
              <span className={`desk-grounded-pill ${groundedPct !== null && groundedPct < 70 ? "warn" : ""}`}>
                ● {groundedPct !== null ? `Grounded ${groundedPct}%` : `Recall ${recallPct}%`} ·{" "}
                {formatLatency(brief.latencyMs)}
              </span>
            </div>

            {renderRichText(brief.answer)}

            {brief.evidence.length > 0 && (
              <div className="desk-cite-strip">
                {brief.evidence.map((ev, evIdx) => {
                  const isSelected =
                    activeSelection?.briefId === brief.id &&
                    activeSelection?.selectedIndex === evIdx;
                  const shortHeading = ev.heading_path
                    ? ev.heading_path.slice(0, 22)
                    : ev.page && ev.page > 1
                      ? `p.${ev.page}`
                      : `chunk #${evIdx + 1}`;
                  return (
                    <button
                      key={evIdx}
                      type="button"
                      className={`desk-cite-tag ${isSelected ? "active" : ""}`}
                      onClick={() =>
                        onSelectCitation({
                          briefId: brief.id,
                          chunks: brief.evidence,
                          selectedIndex: evIdx,
                          answer: brief.answer,
                          steps: brief.agentSteps,
                        })
                      }
                    >
                      <span className="desk-cite-idx">[{evIdx + 1}]</span> {ev.document_title} ·{" "}
                      {shortHeading}
                    </button>
                  );
                })}
              </div>
            )}

            <details className="desk-trace-footer">
              <summary className="desk-mono">
                AGENT REASONING // {routeSummaryTag}{brief.agentSteps.length} STEPS ·{" "}
                {brief.evidence.length} SOURCES VERIFIED · {recallPct}% RECALL SCORE
              </summary>
              <ol className="steps-list">
                {brief.agentSteps.map((s, sIdx) => (
                  <li key={sIdx}>{formatStepLabel(s)}</li>
                ))}
              </ol>
            </details>
          </article>
        );
      })}
    </div>
  );
}
