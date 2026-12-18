import { useCallback, useEffect, useState } from "react";
import { apiRequest } from "../api";
import type { ApprovalItem } from "../types";

interface Props {
  onUnauthorized: () => void;
}

export function ApprovalsView({ onUnauthorized }: Props) {
  const [items, setItems] = useState<ApprovalItem[]>([]);
  const [statusFilter, setStatusFilter] = useState<string>("pending");
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  const loadItems = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const qs = statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : "";
      const data = await apiRequest<ApprovalItem[]>(`/api/v1/approvals${qs}`, {}, onUnauthorized);
      setItems(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load approval queue.");
    } finally {
      setLoading(false);
    }
  }, [statusFilter, onUnauthorized]);

  useEffect(() => {
    void loadItems();
  }, [loadItems]);

  async function handleAction(id: string, action: "approve" | "reject") {
    setBusyId(id);
    setError(null);
    try {
      await apiRequest<ApprovalItem>(
        `/api/v1/approvals/${id}/${action}`,
        { method: "POST" },
        onUnauthorized
      );
      await loadItems();
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to ${action} item.`);
    } finally {
      setBusyId(null);
    }
  }

  return (
    <section className="panel">
      <div className="panel-header">
        <div>
          <h2>Approval Queue</h2>
          <p className="muted">
            Review and approve high-risk agent tool actions before execution.
          </p>
        </div>
        <div className="row gap-sm">
          <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="pending">Pending</option>
            <option value="approved">Approved</option>
            <option value="rejected">Rejected</option>
            <option value="">All Statuses</option>
          </select>
          <button className="btn secondary" type="button" onClick={() => void loadItems()}>
            Refresh
          </button>
        </div>
      </div>

      {error && <div className="alert error">{error}</div>}
      {loading && <p className="muted">Loading approval items...</p>}
      {!loading && items.length === 0 && (
        <div className="empty-box">No approval items match the current filter.</div>
      )}

      <div className="stack">
        {items.map((item) => (
          <article key={item.id} className="card">
            <div className="row between">
              <div className="row gap-sm">
                <span className="badge">{item.item_type}</span>
                <span className={`status-pill ${item.status}`}>{item.status}</span>
              </div>
              <span className="muted small">{new Date(item.created_at).toLocaleString()}</span>
            </div>

            <pre className="json-preview">{JSON.stringify(item.payload_json, null, 2)}</pre>

            {item.status === "pending" && (
              <div className="row gap-sm">
                <button
                  className="btn primary"
                  type="button"
                  disabled={busyId === item.id}
                  onClick={() => void handleAction(item.id, "approve")}
                >
                  Approve
                </button>
                <button
                  className="btn danger"
                  type="button"
                  disabled={busyId === item.id}
                  onClick={() => void handleAction(item.id, "reject")}
                >
                  Reject
                </button>
              </div>
            )}
          </article>
        ))}
      </div>
    </section>
  );
}
