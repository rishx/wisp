// Strict TypeScript contracts matching FastAPI Pydantic v2 responses

export interface OperatorProfile {
  id: string;
  email: string;
  role: "admin" | "operator";
  is_active: boolean;
  created_at: string;
}

export interface CapabilityFlags {
  rag: boolean;
  lead_capture: boolean;
  appointment_booking: boolean;
  human_escalation: boolean;
  whatsapp_nudge: boolean;
  order_lookup: boolean;
  agentic_tools: boolean;
  voice_adapter: boolean;
}

export interface PresetDefinition {
  preset_id: string;
  display_name: string;
  description: string;
  default_confidence_threshold: number;
  config: {
    access_mode: "public_widget" | "internal_auth" | "channel_webhook";
    channels: string[];
    capabilities: CapabilityFlags;
    allowed_tools: string[];
    max_tool_steps_per_turn: number;
    multilingual_hinglish: boolean;
    retrieval_top_k?: number;
    hybrid_search?: boolean;
    system_instructions: string;
    fallback_message: string;
  };
}

export interface TenantRecord {
  id: string;
  slug: string;
  name: string;
  bot_preset: string;
  bot_config_json: {
    access_mode: string;
    channels: string[];
    capabilities: CapabilityFlags;
    allowed_tools: string[];
    max_tool_steps_per_turn: number;
    multilingual_hinglish: boolean;
    retrieval_top_k?: number;
    hybrid_search?: boolean;
    system_instructions: string;
    fallback_message: string;
  };
  is_demo: boolean;
  is_active: boolean;
  expires_at: string | null;
  allowed_domains: string[];
  branding_json: Record<string, unknown>;
  business_hours_json: Record<string, unknown> | null;
  excluded_contacts: string[];
  system_prompt_overrides: string | null;
  confidence_threshold: number;
  monthly_retainer_cents: number;
  monthly_llm_budget_usd: string;
  created_at: string;
  updated_at: string;
}

export interface DocumentRecord {
  id: string;
  tenant_id: string;
  source_type: string;
  title: string;
  source_uri: string;
  status: string;
  chunk_count: number;
  created_at: string;
}

export interface ApprovalItem {
  id: string;
  tenant_id: string | null;
  item_type: "outreach_email" | "demo_link" | "proposal" | "bot_deploy" | "agentic_action" | "return_request";
  status: "pending" | "approved" | "rejected" | "executed" | "expired";
  payload_json: Record<string, unknown>;
  reviewed_by: string | null;
  reviewed_at: string | null;
  created_at: string;
}

export interface WidgetTokenPayload {
  tenant_id: string;
  widget_token: string;
  expires_in_seconds: number;
  embed_snippet: string;
}

export interface AgentStepEvent {
  step: string;
  status?: string;
  tool_name?: string;
  queries?: string[];
  sub_queries?: string[];
  rewritten_query?: string;
  chunks_found?: number;
  chunks_added?: number;
  top_similarity?: number;
  groundedness_score?: number | null;
  route?: string;
  reasons?: string[];
  reason?: string;
  retry_count?: number;
  wider_top_k?: number;
  keyword_coverage?: number;
  latency_ms?: number;
  [key: string]: unknown;
}

export interface EvidenceChunk {
  document_title: string;
  source_uri: string;
  page?: number | null;
  heading_path?: string | null;
  similarity: number;
  excerpt: string;
}

export interface ChatTurnResult {
  conversation_id: string;
  answer: string;
  citations: string[];
  confidence_score: number;
  stage: string;
  status: string;
  needs_human: boolean;
  is_after_hours: boolean;
  budget_fallback: boolean;
  guardrail_triggered?: boolean;
  tool_calls?: Record<string, unknown>[];
  agent_steps?: AgentStepEvent[];
  groundedness_score?: number | null;
  evidence?: EvidenceChunk[];
  latency_ms?: number | null;
}

export interface RedTeamCheckResult {
  check_id: string;
  category: string;
  passed: boolean;
  detail: string;
}

export interface RedTeamReport {
  tenant_id?: string | null;
  passed_count: number;
  total_checks: number;
  readiness_score: number;
  ready: boolean;
  checks: RedTeamCheckResult[];
}
