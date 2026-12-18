"""Deterministic conversation stage transitions and 0-100 lead scoring."""

from app.schemas.chat import CapturedLeadData, ConversationStage

_STAGE_RANK: dict[ConversationStage, int] = {
    "new": 0,
    "qualifying": 1,
    "booked": 2,
    "escalated": 3,
    "closed": 4,
}


def compute_next_stage(
    *,
    current_stage: ConversationStage,
    proposed_stage: ConversationStage,
    needs_human: bool,
) -> ConversationStage:
    """Advance conversation stage deterministically without backward regressions."""
    if current_stage == "closed":
        return "closed"
    if needs_human:
        return "escalated"
    if _STAGE_RANK[proposed_stage] >= _STAGE_RANK[current_stage]:
        return proposed_stage
    return current_stage


def score_captured_lead(lead: CapturedLeadData) -> int:
    """Deterministic 0-100 lead qualification score (never left to LLM math)."""
    score = 0
    if lead.email and "@" in lead.email:
        score += 20
    if lead.phone and len(lead.phone.strip()) >= 7:
        score += 20
    if lead.name and len(lead.name.strip()) >= 2:
        score += 15
    if lead.need and len(lead.need.strip()) >= 3:
        score += 15
    if lead.budget and len(lead.budget.strip()) >= 1:
        score += 15
    if lead.timeline and len(lead.timeline.strip()) >= 2:
        score += 15
    return min(score, 100)
