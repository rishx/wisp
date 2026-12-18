"""Unit tests for Step 1.9: pre-launch Red-Team & Readiness check suite."""

from app.api.v1.chat import router as chat_router
from app.services.rag.redteam import run_security_probes


def test_security_probes_all_pass() -> None:
    results = run_security_probes()
    assert len(results) == 4
    assert all(r.passed for r in results), results


def test_redteam_route_registered() -> None:
    paths = {route.path for route in chat_router.routes}
    assert "/tenants/{tenant_id}/chat/redteam" in paths
