import { useCallback, useEffect, useState } from "react";
import { apiRequest } from "../api";

interface SystemControl {
  key: string;
  enabled: boolean;
  updated_at: string;
}

interface ReadinessCheck {
  status: "ok" | "degraded";
  checks: Record<string, { status: "ok" | "error"; detail?: string | null }>;
}

interface TenantMarginRow {
  tenant_id: string;
  slug: string;
  name: string;
  bot_preset: string;
  is_demo: boolean;
  monthly_retainer_usd: string;
  monthly_llm_budget_usd: string;
  projected_margin_pct: string;
  total_conversations: number;
  after_hours_conversations: number;
  total_messages: number;
  total_leads: number;
}

interface SpendMarginSummary {
  total_active_clients: number;
  total_active_demos: number;
  total_monthly_retainer_usd: string;
  total_monthly_llm_budget_usd: string;
  rows: TenantMarginRow[];
}

interface Props {
  onUnauthorized: () => void;
}

export function HealthSpendView({ onUnauthorized }: Props) {
  const [health, setHealth] = useState<ReadinessCheck | null>(null);
  const [controls, setControls] = useState<SystemControl[]>([]);
  const [summary, setSummary] = useState<SpendMarginSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [c, s] = await Promise.all([
        apiRequest<SystemControl[]>("/api/v1/system-controls", {}, onUnauthorized),
        apiRequest<SpendMarginSummary>("/api/v1/analytics/spend-margin", {}, onUnauthorized),
      ]);
      setControls(c);
      setSummary(s);

      // Health endpoint may return 503 if a dependency is degraded; parse JSON either way
      const hRes = await fetch("/api/v1/health/ready");
      setHealth((await hRes.json()) as ReadinessCheck);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load health/spend telemetry.");
    }
  }, [onUnauthorized]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  async function toggleControl(key: string, current: boolean) {
    setError(null);
    try {
      await apiRequest<SystemControl>(
        `/api/v1/system-controls/${key}`,
        { method: "PATCH", body: JSON.stringify({ enabled: !current }) },
        onUnauthorized
      );
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to toggle kill switch.");
    }
  }

  return (
    <section className="panel stack">
      <div className="panel-header">
        <div>
          <h2>System &amp; Safety</h2>
          <p className="muted">
            Monitor live infrastructure health, workspace usage, and emergency kill switches.
          </p>
        </div>
        <button className="btn secondary" type="button" onClick={() => void loadAll()}>
          Refresh
        </button>
      </div>

      {error && <div className="alert error">{error}</div>}

      {/* Live Infrastructure Health */}
      <div className="kpi-grid">
        {health &&
          Object.entries(health.checks).map(([name, info]) => (
            <div key={name} className="card">
              <div className="muted small">{name.toUpperCase()}</div>
              <div className={`kpi-val ${info.status === "ok" ? "text-ok" : "text-err"}`}>
                {info.status === "ok" ? "HEALTHY" : `ERROR (${info.detail || "down"})`}
              </div>
            </div>
          ))}
        {summary && (
          <div className="card">
            <div className="muted small">ACTIVE WORKSPACES</div>
            <div className="kpi-val">
              {summary.total_active_clients + summary.total_active_demos}
            </div>
          </div>
        )}
      </div>

      {/* Emergency Kill Switches */}
      <div className="card stack-sm">
        <h3>Emergency Kill Switches</h3>
        {controls.map((ctrl) => (
          <div key={ctrl.key} className="row between doc-row">
            <div>
              <strong>{ctrl.key}</strong>
              <div className="muted small">
                Status: {ctrl.enabled ? "PAUSED (HTTP 503 active)" : "RUNNING normally"}
              </div>
            </div>
            <button
              type="button"
              className={`btn ${ctrl.enabled ? "primary" : "danger"}`}
              onClick={() => void toggleControl(ctrl.key, ctrl.enabled)}
            >
              {ctrl.enabled ? "Resume Service" : "PAUSE NOW"}
            </button>
          </div>
        ))}
      </div>

      {/* Spend vs Retainer Margin Table */}
      {summary && (
        <div className="card">
          <h3>Workspace Usage</h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>Workspace</th>
                <th>Preset</th>
                <th>LLM Cap</th>
                <th>Chats (After-Hrs)</th>
                <th>Leads</th>
              </tr>
            </thead>
            <tbody>
              {summary.rows.map((r) => (
                <tr key={r.tenant_id}>
                  <td>
                    <strong>{r.name}</strong> {r.is_demo && <span className="badge">DEMO</span>}
                  </td>
                  <td>{r.bot_preset}</td>
                  <td>${r.monthly_llm_budget_usd}</td>
                  <td>
                    {r.total_conversations} ({r.after_hours_conversations})
                  </td>
                  <td>{r.total_leads}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
