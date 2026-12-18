"""Pre-AI Deterministic Gate for Meta WhatsApp Cloud API (runs BEFORE any LLM call)."""

from dataclasses import dataclass
from typing import Literal

GateAction = Literal[
    "allow", "drop_self", "drop_group", "opt_out", "opt_in", "drop_excluded", "drop_suppressed"
]

_STOP_KEYWORDS: frozenset[str] = frozenset({"stop", "unsubscribe", "cancel", "optout", "opt-out"})
_START_KEYWORDS: frozenset[str] = frozenset({"start", "subscribe", "unstop", "resume"})


@dataclass(frozen=True)
class WhatsAppGateDecision:
    action: GateAction
    sender_phone: str
    reason: str


def evaluate_whatsapp_pre_ai_gate(
    *,
    sender_phone: str,
    business_phone_number_id: str | None,
    message_text: str,
    is_group_message: bool,
    excluded_contacts: list[str],
    is_suppressed: bool,
) -> WhatsAppGateDecision:
    """Deterministically filter self/group/STOP/START/excluded/suppressed before invoking any LLM."""
    norm_sender = sender_phone.strip().lower()
    norm_text = message_text.strip().lower()

    # 1. Drop self-messages (business echoes)
    if business_phone_number_id and norm_sender == business_phone_number_id.strip().lower():
        return WhatsAppGateDecision(
            action="drop_self", sender_phone=norm_sender, reason="Business self-message echo"
        )

    # 2. Drop group chats strictly (1:1 customer-initiated inbound only)
    if is_group_message or norm_sender.endswith("@g.us"):
        return WhatsAppGateDecision(
            action="drop_group", sender_phone=norm_sender, reason="Group chat ignored by policy"
        )

    # 3. Deterministic STOP / START opt-out compliance
    first_word = norm_text.split()[0] if norm_text else ""
    if norm_text in _STOP_KEYWORDS or first_word in _STOP_KEYWORDS:
        return WhatsAppGateDecision(
            action="opt_out", sender_phone=norm_sender, reason="User sent STOP/unsubscribe"
        )
    if norm_text in _START_KEYWORDS or first_word in _START_KEYWORDS:
        return WhatsAppGateDecision(
            action="opt_in", sender_phone=norm_sender, reason="User sent START/subscribe"
        )

    # 4. Skip per-tenant excluded contacts (staff / VIPs)
    excluded_set = {c.strip().lower() for c in excluded_contacts if c.strip()}
    if norm_sender in excluded_set:
        return WhatsAppGateDecision(
            action="drop_excluded", sender_phone=norm_sender, reason="Sender in excluded_contacts"
        )

    # 5. Drop previously suppressed contacts
    if is_suppressed:
        return WhatsAppGateDecision(
            action="drop_suppressed", sender_phone=norm_sender, reason="Sender in suppression_list"
        )

    return WhatsAppGateDecision(
        action="allow", sender_phone=norm_sender, reason="Passed pre-AI gate"
    )
