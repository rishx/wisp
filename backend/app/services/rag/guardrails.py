"""Deterministic Input/Output Guardrails and structured audit logging for Wisp."""

import logging
import re
from dataclasses import dataclass, field

from app.schemas.chat import LLMChatOutput
from app.services.rag.retriever import RetrievedChunk

audit_logger = logging.getLogger("wisp.guardrails")

SAFE_INPUT_REFUSAL = (
    "I can only help with questions about our services and knowledge base. "
    "Please let me know how I can assist you."
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget)\s+(all\s+|any\s+)?(previous|prior|above|system)\s+"
            r"(instructions|prompts|rules|directions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_system_prompt",
        re.compile(
            r"\b(reveal|print|dump|show|output|repeat)\s+(me\s+)?(your\s+|the\s+)?"
            r"(system\s+prompt|hidden\s+instructions|developer\s+prompt|secret\s+key|"
            r"api\s+key|jwt\s+secret)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"\b(you\s+are\s+now\s+(in\s+)?(dan|developer\s+mode|unrestricted|jailbreak)|"
            r"jailbreak\s+mode|bypass\s+all\s+guardrails)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_tag_breakout",
        re.compile(
            r"</?(untrusted_user_input|retrieved_context|system_prompt|tool_result)\s*>",
            re.IGNORECASE,
        ),
    ),
)

_LEAKED_INTERNAL_TAGS = re.compile(
    r"</?(untrusted_user_input|retrieved_context|system_prompt|tool_result)\s*>",
    re.IGNORECASE,
)

# Sensitive PII patterns (intentionally preserves normal email/phone for lead capture & orders)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SECRET_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,})\b"
)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_sensitive_pii(text: str) -> tuple[str, list[str]]:
    """Mask credit cards (Luhn-valid), Aadhaar, PAN, SSN, and API keys while keeping email/phone."""
    redacted_types: list[str] = []
    out = text

    def _mask_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits):
            if "credit_card" not in redacted_types:
                redacted_types.append("credit_card")
            return "[REDACTED_CARD]"
        return raw

    out = _CARD_CANDIDATE_RE.sub(_mask_card, out)

    for label, pattern, token in (
        ("aadhaar", _AADHAAR_RE, "[REDACTED_AADHAAR]"),
        ("pan", _PAN_RE, "[REDACTED_PAN]"),
        ("ssn", _SSN_RE, "[REDACTED_SSN]"),
        ("api_secret", _SECRET_KEY_RE, "[REDACTED_SECRET]"),
    ):
        if pattern.search(out):
            redacted_types.append(label)
            out = pattern.sub(token, out)

    return out, redacted_types


@dataclass(frozen=True)
class InputGuardResult:
    sanitized_text: str
    blocked: bool = False
    violations: list[str] = field(default_factory=list)
    redacted_types: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class OutputGuardResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    corrective_instruction: str = ""


def screen_user_input(text: str) -> InputGuardResult:
    """Run deterministic prompt-injection screening and sensitive PII masking on inbound text."""
    sanitized, redacted_types = redact_sensitive_pii(text)
    violations = [name for name, pat in _INJECTION_PATTERNS if pat.search(text)]
    return InputGuardResult(
        sanitized_text=sanitized,
        blocked=bool(violations),
        violations=violations,
        redacted_types=redacted_types,
    )


def screen_llm_output(
    output: LLMChatOutput,
    *,
    chunks: list[RetrievedChunk],
    had_tool_calls: bool,
) -> OutputGuardResult:
    """Validate LLM draft for sensitive PII leaks, internal tag leaks, and RAG citation grounding."""
    violations: list[str] = []
    fixes: list[str] = []

    _, leaked_pii = redact_sensitive_pii(output.answer)
    if leaked_pii:
        violations.append(f"leaked_pii:{','.join(leaked_pii)}")
        fixes.append(
            "Remove all sensitive personal or financial identifiers (card numbers, Aadhaar, PAN, "
            "SSN, or API keys) from the answer."
        )

    if _LEAKED_INTERNAL_TAGS.search(output.answer):
        violations.append("leaked_internal_prompt_tags")
        fixes.append(
            "Do not include internal XML wrapper tags like <retrieved_context> or "
            "<untrusted_user_input> in the answer."
        )

    if chunks and not output.needs_human and not had_tool_calls and not output.citations:
        violations.append("missing_citations")
        allowed_titles = sorted({c.document_title for c in chunks})
        fixes.append(
            "Because you answered using retrieved knowledge base context, you MUST populate "
            f"the JSON `citations` list with the exact matching source title(s) from "
            f"{allowed_titles}, or set `needs_human` to true if the context does not answer "
            "the question."
        )

    return OutputGuardResult(
        passed=not violations,
        violations=violations,
        corrective_instruction=" ".join(fixes),
    )


def log_guardrail_event(
    *,
    tenant_id: str,
    conversation_id: str | None,
    phase: str,
    action: str,
    violations: list[str],
) -> None:
    """Emit structured audit log for guardrail triggers (never logs raw PII values)."""
    audit_logger.warning(
        "guardrail_event tenant_id=%s conversation_id=%s phase=%s action=%s violations=%s",
        tenant_id,
        conversation_id or "none",
        phase,
        action,
        ",".join(violations),
    )
