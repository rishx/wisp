import { FormEvent, useCallback, useEffect, useState } from "react";
import { apiRequest, getStoredToken, setStoredToken } from "./api";
import { ApprovalsView } from "./components/ApprovalsView";
import { HealthSpendView } from "./components/HealthSpendView";
import { LandingView } from "./components/LandingView";
import { TenantsView } from "./components/TenantsView";
import type { OperatorProfile } from "./types";

type ViewId = "home" | "tenants" | "approvals" | "health";

export default function App() {
  const [operator, setOperator] = useState<OperatorProfile | null>(null);
  const [activeView, setActiveView] = useState<ViewId>("home");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);

  const handleLogout = useCallback(() => {
    setStoredToken(null);
    setOperator(null);
  }, []);

  const fetchMe = useCallback(async () => {
    if (!getStoredToken()) {
      setCheckingAuth(false);
      return;
    }
    try {
      const me = await apiRequest<OperatorProfile>("/api/v1/auth/me", {}, handleLogout);
      setOperator(me);
    } catch {
      setStoredToken(null);
    } finally {
      setCheckingAuth(false);
    }
  }, [handleLogout]);

  useEffect(() => {
    void fetchMe();
  }, [fetchMe]);

  async function handleLogin(e: FormEvent) {
    e.preventDefault();
    setAuthError(null);
    try {
      const res = await apiRequest<{ access_token: string }>("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ email: email.trim(), password }),
      });
      setStoredToken(res.access_token);
      setActiveView("tenants");
      await fetchMe();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Login failed.");
    }
  }

  if (checkingAuth) {
    return <div className="center-screen muted">Loading Wisp...</div>;
  }

  if (!operator) {
    return (
      <LandingView
        email={email}
        password={password}
        authError={authError}
        onEmailChange={setEmail}
        onPasswordChange={setPassword}
        onLogin={(e) => void handleLogin(e)}
      />
    );
  }

  if (activeView === "home") {
    return (
      <LandingView
        email={email}
        password={password}
        authError={authError}
        onEmailChange={setEmail}
        onPasswordChange={setPassword}
        onLogin={(e) => void handleLogin(e)}
        isSignedIn
        onEnterConsole={() => setActiveView("tenants")}
      />
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="row gap-md">
          <button
            type="button"
            className="brand"
            style={{ background: "none", border: "none", cursor: "pointer", padding: 0 }}
            onClick={() => setActiveView("home")}
            title="View Wisp Home"
          >
            <span className="brand-dot" />
            Wisp
          </button>
          <nav className="nav-tabs">
            <button
              type="button"
              className={activeView === "tenants" ? "active" : ""}
              onClick={() => setActiveView("tenants")}
            >
              Workspaces
            </button>
            <button
              type="button"
              className={activeView === "approvals" ? "active" : ""}
              onClick={() => setActiveView("approvals")}
            >
              Approvals
            </button>
            <button
              type="button"
              className={activeView === "health" ? "active" : ""}
              onClick={() => setActiveView("health")}
            >
              System &amp; Safety
            </button>
          </nav>
        </div>
        <div className="row gap-sm">
          <span className="admin-pill"><span className="live-dot" />Admin</span>
          <button className="btn secondary small" type="button" onClick={handleLogout}>
            Sign Out
          </button>
        </div>
      </header>

      <main key={activeView} className="content view-enter">
        {activeView === "tenants" && <TenantsView onUnauthorized={handleLogout} />}
        {activeView === "approvals" && <ApprovalsView onUnauthorized={handleLogout} />}
        {activeView === "health" && <HealthSpendView onUnauthorized={handleLogout} />}
      </main>
    </div>
  );
}
