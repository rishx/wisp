"""Per-step agentic trajectory tracker persisted alongside messages.token_usage_json."""

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnTrajectoryTracker:
    """Collects per-step latencies and agentic execution counts for a single chat turn."""

    route: str = "fast_rag"
    route_reasons: list[str] = field(default_factory=list)
    corrective_retries: int = 0
    tool_step_count: int = 0
    started_at: float = field(default_factory=time.perf_counter)
    step_timings: list[dict[str, Any]] = field(default_factory=list)

    def record_step(
        self,
        step_name: str,
        *,
        started_at: float,
        meta: dict[str, Any] | None = None,
    ) -> int:
        """Record elapsed milliseconds for a pipeline stage and return the rounded latency."""
        elapsed_ms = max(0, int((time.perf_counter() - started_at) * 1000))
        entry: dict[str, Any] = {"step": step_name, "latency_ms": elapsed_ms}
        if meta:
            entry.update(meta)
        self.step_timings.append(entry)
        return elapsed_ms

    def to_payload(self) -> dict[str, Any]:
        """Build a compact JSON-serializable trajectory summary for DB persistence & traces."""
        total_ms = max(0, int((time.perf_counter() - self.started_at) * 1000))
        return {
            "route": self.route,
            "route_reasons": list(self.route_reasons),
            "step_count": len(self.step_timings),
            "tool_step_count": self.tool_step_count,
            "corrective_retries": self.corrective_retries,
            "total_latency_ms": total_ms,
            "steps": list(self.step_timings),
        }


def attach_trajectory_to_usage(
    token_usage: dict[str, Any] | None,
    trajectory: dict[str, Any],
) -> dict[str, Any]:
    """Merge trajectory metadata into token_usage_json without overwriting token counts."""
    merged: dict[str, Any] = dict(token_usage) if isinstance(token_usage, dict) else {}
    merged["trajectory"] = trajectory
    return merged
