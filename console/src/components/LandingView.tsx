import { FormEvent, useState } from "react";

interface Props {
  email: string;
  password: string;
  authError: string | null;
  onEmailChange: (v: string) => void;
  onPasswordChange: (v: string) => void;
  onLogin: (e: FormEvent) => void;
  isSignedIn?: boolean;
  onEnterConsole?: () => void;
}

const STACK_ITEMS = [
  "FastAPI",
  "PostgreSQL 16",
  "pgvector",
  "Valkey",
  "LiteLLM",
  "React",
  "TypeScript",
  "Docker",
  "MIT License",
];

const FEATURES = [
  {
    title: "Hybrid vector + full-text + reranker",
    desc: "Fuses pgvector cosine similarity with PostgreSQL full-text search via Reciprocal Rank Fusion and re-scores top chunks across files up to 25 MB.",
  },
  {
    title: "Click-to-verify citations & 3-pane inspector",
    desc: "Every answer renders compact source cards, Grounded %, Recall %, latency, and a side-by-side excerpt inspector with highlighted matching terms.",
  },
  {
    title: "PostgreSQL FORCE RLS isolation",
    desc: "Every workspace query runs under PostgreSQL FORCE ROW LEVEL SECURITY with a non-superuser role so workspaces cannot read each other's rows.",
  },
  {
    title: "Bounded tools & human approvals",
    desc: "Toggle up to 9 allowlisted tools per workspace (max 3 steps/turn). Sensitive write actions queue for explicit human approval before webhook execution.",
  },
];

const FAQS = [
  {
    q: "What is Wisp?",
    a: "Wisp is a self-hosted, MIT-licensed Agentic RAG platform. It combines hybrid pgvector + PostgreSQL full-text retrieval, second-stage reranking, bounded multi-step tool calling, click-to-verify citations, human approvals, and PostgreSQL row-level isolation in one lean stack.",
  },
  {
    q: "How much RAM does Wisp need to self-host?",
    a: "Unlike heavier stacks that require Elasticsearch or Vespa (10–16 GB RAM), Wisp runs PostgreSQL 16 + pgvector, Valkey, LiteLLM, and FastAPI comfortably on a single local machine or lightweight VM via docker-compose.yml.",
  },
  {
    q: "Why does the console have a login?",
    a: "When deployed on your own server with your API keys, the local admin login protects your workspaces, documents, and approval queue from strangers. Visitors chatting in the embedded widget never log in.",
  },
  {
    q: "How does Wisp prevent hallucinations?",
    a: "Every turn runs through an input guard, hybrid retrieval + reranking, a low-evidence rewrite pass, a similarity gate, an output guard with 1 corrective retry, and live groundedness scoring tied to clickable source cards.",
  },
];

export function LandingView({
  email,
  password,
  authError,
  onEmailChange,
  onPasswordChange,
  onLogin,
  isSignedIn = false,
  onEnterConsole,
}: Props) {
  const [openFaq, setOpenFaq] = useState<number | null>(0);

  return (
    <div className="v-shell">
      <header className="topbar">
        <span className="brand">
          <span className="brand-dot" />
          Wisp
        </span>
        <div className="row gap-sm">
          <a className="nav-link" href="#architecture">Features</a>
          <a className="nav-link" href="#faq">FAQs</a>
          {isSignedIn && onEnterConsole ? (
            <button className="btn primary small" type="button" onClick={onEnterConsole}>
              Open Console
            </button>
          ) : (
            <a className="btn primary small" href="#signin" style={{ textDecoration: "none" }}>
              Sign In
            </a>
          )}
        </div>
      </header>

      <section className="v-hero">
        <span className="login-pill">Wisp · Open-source Agentic RAG</span>
        <h1 className="v-hero-title">
          Meet Wisp.
          <br />
          Agentic RAG on your own stack.
        </h1>
        <p className="v-hero-sub">
          Self-hosted multi-step retrieval, click-to-verify citations, and approval-gated tools in
          pure Python and PostgreSQL — built to run on a single VM.
        </p>

        <div className="row gap-sm" style={{ justifyContent: "center", marginTop: 24, flexWrap: "wrap" }}>
          {isSignedIn && onEnterConsole ? (
            <button className="btn primary" type="button" onClick={onEnterConsole}>
              Go to Workspaces
            </button>
          ) : (
            <a className="btn primary" href="#signin" style={{ textDecoration: "none" }}>
              Sign In to Console
            </a>
          )}
          <a className="btn secondary" href="#architecture" style={{ textDecoration: "none" }}>
            See Features
          </a>
        </div>

        <div className="v-stack-row" aria-label="Built with">
          {STACK_ITEMS.map((item) => (
            <span key={item} className="v-stack-pill">{item}</span>
          ))}
        </div>
      </section>

      <section id="architecture" className="v-band">
        <div className="v-inner">
          <span className="section-pill">Core Platform</span>
          <h2 className="v-title">Built for verifiable answers, not black-box prompts.</h2>
          <p className="muted v-lead">
            Every turn runs a transparent retrieval and tool loop with PostgreSQL tenant isolation,
            live groundedness scoring, and clickable evidence excerpts.
          </p>
          <div className="v-bento">
            {FEATURES.map((f) => (
              <div key={f.title} className="v-card">
                <h3>{f.title}</h3>
                <p className="muted small">{f.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section id="faq" className="v-band">
        <div className="v-inner">
          <span className="section-pill">FAQs</span>
          <h2 className="v-title">Common questions.</h2>
          <div className="v-faq-list">
            {FAQS.map((item, idx) => {
              const isOpen = openFaq === idx;
              return (
                <div key={item.q} className={`v-faq-item ${isOpen ? "open" : ""}`}>
                  <button
                    type="button"
                    className="v-faq-q"
                    onClick={() => setOpenFaq(isOpen ? null : idx)}
                  >
                    <span>{item.q}</span>
                    <span>{isOpen ? "−" : "+"}</span>
                  </button>
                  {isOpen && <p className="v-faq-a muted small">{item.a}</p>}
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {!isSignedIn && (
        <section id="signin" className="v-band">
          <div className="v-inner">
            <form
              className="card login-card stack-sm"
              style={{ margin: "0 auto" }}
              onSubmit={onLogin}
            >
              <span className="login-pill">Self-hosted admin</span>
              <h2>Sign in to Wisp</h2>
              <p className="muted small">
                Manage your Agentic RAG workspaces, sources, tools, and approvals.
              </p>
              {authError && <div className="alert error">{authError}</div>}
              <input
                type="email"
                placeholder="Email address"
                value={email}
                onChange={(e) => onEmailChange(e.target.value)}
                required
              />
              <input
                type="password"
                placeholder="Password"
                value={password}
                onChange={(e) => onPasswordChange(e.target.value)}
                required
              />
              <button className="btn primary" type="submit">
                Sign In
              </button>
            </form>
          </div>
        </section>
      )}

      <footer className="v-footer">
        <span className="brand">
          <span className="brand-dot" />
          Wisp
        </span>
        <span className="muted small">MIT Licensed · Self-Hosted Agentic RAG</span>
      </footer>
    </div>
  );
}
