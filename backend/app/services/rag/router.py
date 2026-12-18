"""Deterministic pre-retrieval adaptive query router for Wisp Agentic RAG.

Classifies inbound queries upfront (zero extra LLM latency/tokens) into:
- ``fast_rag``: simple single-fact lookups routed straight to 1-pass Hybrid RRF + MMR
  without compound decomposition, broad fan-out, or tool-catalog prompt bloat.
- ``agentic_loop``: multi-hop, comparative, broad-overview, live-URL, document-exploration,
  or CRM/action queries that need multi-step planning and bounded allowlisted tools.
"""

import re
from dataclasses import dataclass
from typing import Literal

QueryRoute = Literal["fast_rag", "agentic_loop"]

# Tools that indicate CRM, order, quote, or write-action workflows
_ACTION_OR_CRM_TOOLS = frozenset(
    {
        "crm_lookup_contact",
        "lookup_order_status",
        "generate_quote_draft",
        "create_crm_deal",
        "create_support_ticket",
        "create_booking_request",
        "submit_return_request",
        "trigger_client_webhook",
    }
)

_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)

_COMPARATIVE_RE = re.compile(
    r"\b("
    r"compare|comparison|versus|vs\.?|contrast|"
    r"difference\s+between|differences\s+between|"
    r"how\s+does\s+.+?\s+differ|differ\s+from|"
    r"cross[- ]reference|pros\s+and\s+cons|trade[- ]?offs?|"
    r"better\s+than|which\s+(?:one|plan|option|tier)\s+is\s+better"
    r")\b",
    re.IGNORECASE,
)

# Cues that require live CRM/order lookup, quoting, or approval-gated write actions
_CRM_OR_ACTION_RE = re.compile(
    r"("
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\bORD[-_]?\d+\b|"
    r"\b(?:"
    r"crm|hubspot|contact\s+info|account\s+status|open\s+deals?|"
    r"create\s+(?:a\s+)?(?:deal|ticket|booking|appointment|return)|"
    r"open\s+(?:a\s+)?(?:ticket|case|deal)|"
    r"submit\s+(?:a\s+)?(?:return|refund|ticket)|"
    r"book\s+(?:a|an)\s+(?:call|demo|meeting|appointment)|"
    r"schedule\s+(?:a|an)\s+(?:call|demo|meeting|appointment)|"
    r"order\s+(?:status|number|id|#\d+)|track\s+(?:my\s+)?order|"
    r"return\s+(?:my\s+)?order|request\s+(?:a\s+)?refund|"
    r"quote\s+me|generate\s+(?:a\s+)?quote|webhook"
    r")\b"
    r")",
    re.IGNORECASE,
)

_DOC_EXPLORATION_RE = re.compile(
    r"\b("
    r"list\s+(?:all\s+)?(?:documents|docs|files|sources)|"
    r"what\s+(?:documents|docs|files)\s+(?:do\s+you\s+have|are\s+(?:uploaded|indexed|available))|"
    r"which\s+(?:documents|docs|files)|"
    r"table\s+of\s+contents|read\s+(?:the\s+)?section"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryRouteDecision:
    """Immutable routing decision emitted before retrieval begins."""

    route: QueryRoute
    reasons: tuple[str, ...]
    is_broad_overview: bool
    sub_queries: tuple[str, ...]


def classify_query_route(
    *,
    query: str,
    raw_user_text: str,
    allowed_tools: list[str],
    is_broad_overview: bool,
    compound_sub_queries: list[str],
) -> QueryRouteDecision:
    """Classify an inbound query into ``fast_rag`` or ``agentic_loop`` before retrieval.

    Deterministic rules keep simple single-fact queries on the low-latency 1-pass Hybrid
    RRF + MMR path while routing complex, comparative, broad, URL, or CRM/action queries
    through the bounded agentic loop.
    """
    reasons: list[str] = []
    allowed_set = set(allowed_tools)

    # 1. Live public URL grounding requires fetch_public_webpage tool execution
    if "fetch_public_webpage" in allowed_set and _URL_RE.search(raw_user_text):
        reasons.append("live_url_grounding")

    # 2. Broad overview queries require 4-band positional stratification & wider top_k
    if is_broad_overview:
        reasons.append("broad_overview")

    # 3. Compound multi-part questions benefit from parallel sub-query decomposition
    if len(compound_sub_queries) > 1:
        reasons.append("multi_hop_compound")

    # 4. Comparative / cross-referencing questions benefit from agentic multi-step retrieval
    if _COMPARATIVE_RE.search(query):
        reasons.append("comparative_query")

    # 5. CRM, order, quote, or write-action intents only trigger when matching tools exist
    if (allowed_set & _ACTION_OR_CRM_TOOLS) and (
        _CRM_OR_ACTION_RE.search(raw_user_text) or _CRM_OR_ACTION_RE.search(query)
    ):
        reasons.append("crm_or_action_intent")

    # 6. Explicit KB document/section exploration cues
    if allowed_set and _DOC_EXPLORATION_RE.search(query):
        reasons.append("document_exploration")

    if reasons:
        return QueryRouteDecision(
            route="agentic_loop",
            reasons=tuple(reasons),
            is_broad_overview=is_broad_overview,
            sub_queries=tuple(compound_sub_queries),
        )

    return QueryRouteDecision(
        route="fast_rag",
        reasons=("simple_single_fact",),
        is_broad_overview=False,
        sub_queries=(query.strip(),),
    )
