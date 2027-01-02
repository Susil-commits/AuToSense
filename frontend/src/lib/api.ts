export type EngineStatus = "healthy" | "warning" | "critical" | "unscored";
export type EngineSplit = "train" | "test";

export interface EngineSummary {
  id: string;
  dataset: string;
  split: EngineSplit;
  unit_id: number;
  status: EngineStatus;
  last_cycle: number;
  predicted_rul: number | null;
  is_rul_capped: boolean;
  anomaly_score: number | null;
  health_index: number | null;
  model_version: string | null;
}

export interface EngineListResponse {
  engines: EngineSummary[];
  total: number;
  counts_by_status: Record<string, number>;
}

export interface FleetSummaryResponse {
  dataset: string | null;
  split: string | null;
  total: number;
  scored: number;
  healthy: number;
  warning: number;
  critical: number;
  unscored: number;
  capped_rul_count: number;
}

export interface EngineDetail extends EngineSummary {
  reading_count: number;
  active_sensors: string[];
  created_at: string;
}

export interface EnginePredictionResponse {
  engine_id: string;
  cycle: number;
  predicted_rul: number;
  is_rul_capped: boolean;
  rul_display: string;
  anomaly_score: number;
  health_index: number;
  status: EngineStatus;
  model_version: string;
  created_at: string;
}

export interface ShapFeatureAttribution {
  feature: string;
  shap_value: number;
  feature_value: number;
  direction: "protective" | "risk_increasing";
}

export interface EngineExplanationResponse {
  engine_id: string;
  cycle: number;
  model_version: string;
  base_value: number;
  top_features: ShapFeatureAttribution[];
  caption: string;
  created_at: string;
}

export interface TelemetryPoint {
  cycle: number;
  op1: number | null;
  op2: number | null;
  op3: number | null;
  sensors: Record<string, number>;
}

export interface EngineTelemetryResponse {
  engine_id: string;
  total_points: number;
  available_sensors: string[];
  readings: TelemetryPoint[];
}

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/$/, "");

async function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(
      `API ${response.status} ${response.statusText}${detail ? `: ${detail}` : ""}`
    );
  }
  return (await response.json()) as T;
}

async function apiGetOptional<T>(
  path: string,
  signal?: AbortSignal
): Promise<T | null> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { Accept: "application/json" },
    signal,
  });
  if (response.status === 404) return null;
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(
      `API ${response.status} ${response.statusText}${detail ? `: ${detail}` : ""}`
    );
  }
  return (await response.json()) as T;
}

export function fetchFleetSummary(
  params?: { dataset?: string; split?: string },
  signal?: AbortSignal
): Promise<FleetSummaryResponse> {
  const query = new URLSearchParams();
  if (params?.dataset) query.set("dataset", params.dataset);
  if (params?.split) query.set("split", params.split);
  const qs = query.toString();
  return apiGet<FleetSummaryResponse>(
    `/api/v1/fleet/summary${qs ? `?${qs}` : ""}`,
    signal
  );
}

export function fetchEngines(
  params?: { dataset?: string; split?: string; status?: string },
  signal?: AbortSignal
): Promise<EngineListResponse> {
  const query = new URLSearchParams();
  if (params?.dataset) query.set("dataset", params.dataset);
  if (params?.split) query.set("split", params.split);
  if (params?.status) query.set("status", params.status);
  const qs = query.toString();
  return apiGet<EngineListResponse>(
    `/api/v1/engines${qs ? `?${qs}` : ""}`,
    signal
  );
}

export function fetchEngineDetail(
  engineId: string,
  signal?: AbortSignal
): Promise<EngineDetail> {
  return apiGet<EngineDetail>(
    `/api/v1/engines/${encodeURIComponent(engineId)}`,
    signal
  );
}

export function fetchEnginePrediction(
  engineId: string,
  signal?: AbortSignal
): Promise<EnginePredictionResponse | null> {
  return apiGetOptional<EnginePredictionResponse>(
    `/api/v1/engines/${encodeURIComponent(engineId)}/prediction`,
    signal
  );
}

export function fetchEngineExplanation(
  engineId: string,
  signal?: AbortSignal
): Promise<EngineExplanationResponse | null> {
  return apiGetOptional<EngineExplanationResponse>(
    `/api/v1/engines/${encodeURIComponent(engineId)}/explanation`,
    signal
  );
}

export function fetchEngineTelemetry(
  engineId: string,
  options?: { sensors?: string[]; limit?: number; offset?: number },
  signal?: AbortSignal
): Promise<EngineTelemetryResponse> {
  const query = new URLSearchParams();
  if (options?.sensors && options.sensors.length > 0) {
    query.set("sensors", options.sensors.join(","));
  }
  if (options?.limit) query.set("limit", String(options.limit));
  if (options?.offset) query.set("offset", String(options.offset));
  const qs = query.toString();
  return apiGet<EngineTelemetryResponse>(
    `/api/v1/engines/${encodeURIComponent(engineId)}/telemetry${qs ? `?${qs}` : ""}`,
    signal
  );
}

export type RetrievalStage = "vector" | "text" | "hybrid_rrf" | "hybrid_rerank";

export interface KnowledgeDocumentSummary {
  id: number;
  doc_key: string;
  title: string;
  source_url: string;
  license: string;
  page_count: number;
  chunk_count: number;
  date_retrieved: string;
  chunk_config: string;
}

export interface KnowledgeDocumentsResponse {
  documents: KnowledgeDocumentSummary[];
  total: number;
}

export interface KnowledgeSearchResult {
  chunk_id: number;
  document_id: number;
  doc_key: string;
  document_title: string;
  page: number;
  chunk_index: number;
  source_url: string;
  license: string;
  chunk_text: string;
  vector_score: number | null;
  text_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  retrieval_stage: string;
}

export interface KnowledgeSearchResponse {
  query: string;
  mode: RetrievalStage;
  k: number;
  total_results: number;
  results: KnowledgeSearchResult[];
}

export function fetchKnowledgeDocuments(
  signal?: AbortSignal
): Promise<KnowledgeDocumentsResponse> {
  return apiGet<KnowledgeDocumentsResponse>(
    "/api/v1/knowledge/documents",
    signal
  );
}

export function searchKnowledge(
  q: string,
  mode: RetrievalStage = "hybrid_rerank",
  k = 5,
  signal?: AbortSignal
): Promise<KnowledgeSearchResponse> {
  const query = new URLSearchParams({ q, mode, k: String(k) });
  return apiGet<KnowledgeSearchResponse>(
    `/api/v1/knowledge/search?${query.toString()}`,
    signal
  );
}

export type ActionTier =
  | "MONITOR"
  | "INCREASED_MONITORING"
  | "SCHEDULE_INSPECTION"
  | "URGENT_REVIEW";

export interface TriggeredRule {
  rule_id: string;
  description: string;
  threshold_summary: string;
  tier: ActionTier;
}

export interface ResearchChunk {
  chunk_id: string;
  db_chunk_id: number;
  doc_key: string;
  document_title: string;
  page: number;
  license: string;
  source_url: string;
  excerpt: string;
  vector_score: number | null;
  text_score: number | null;
  rerank_score: number | null;
  retrieval_stage: string;
}

export interface AgentStep {
  node: string;
  status: string;
  input_summary: string;
  output_summary: string;
  latency_ms: number;
  tokens_in: number | null;
  tokens_out: number | null;
  metadata: Record<string, unknown>;
}

export interface RecommendationRecord {
  id: number;
  run_id: string;
  engine_id: string;
  tier: ActionTier;
  triggered_rules: TriggeredRule[];
  rule_strength: string;
  explanation: {
    tier: ActionTier;
    risk_summary: string;
    key_drivers: { statement: string; fact_ids: string[] }[];
    evidence: { statement: string; chunk_ids: string[] }[];
    caveats: string[];
  };
  validation: {
    passed: boolean;
    errors: string[];
    used_template_fallback: boolean;
    retry_count: number;
  };
  research_context: ResearchChunk[];
  approval_status: "auto_finalized" | "pending" | "approved" | "rejected" | "edited";
  reviewer: string | null;
  review_notes: string | null;
  reviewed_at: string | null;
  provider: string | null;
  model: string | null;
  created_at: string | null;
}

export interface AgentRunDetail {
  run: {
    id: string;
    engine_id: string;
    status: string;
    provider: string | null;
    model: string | null;
    error_message: string | null;
    created_at: string | null;
    updated_at: string | null;
  };
  steps: AgentStep[];
  recommendation: RecommendationRecord | null;
}

export interface AskResponse {
  engine_id: string;
  question: string;
  intent: string;
  answer: string;
  cited_fact_ids: string[];
  cited_chunk_ids: string[];
  validation: {
    passed: boolean;
    errors: string[];
    used_template_fallback: boolean;
  };
  provider: string;
  model: string;
  refused: boolean;
}

export async function streamInvestigate(
  engineId: string,
  provider: "groq" | "gemini",
  onEvent: (eventType: string, payload: Record<string, unknown>) => void,
  signal?: AbortSignal
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/v1/agent/investigate`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ engine_id: engineId, provider }),
    signal,
  });
  if (!response.ok || !response.body) {
    throw new Error(`Investigation failed: HTTP ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      let eventType = "message";
      let dataLine = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) eventType = line.slice(6).trim();
        if (line.startsWith("data:")) dataLine += line.slice(5).trim();
      }
      if (dataLine) {
        onEvent(eventType, JSON.parse(dataLine) as Record<string, unknown>);
      }
    }
  }
}

export async function submitAgentApproval(
  runId: string,
  payload: { decision: "approve" | "reject" | "edit"; reviewer: string; notes: string }
): Promise<AgentRunDetail> {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/agent/runs/${encodeURIComponent(runId)}/approval`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }
  );
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(`Approval failed (${response.status}): ${detail}`);
  }
  return (await response.json()) as AgentRunDetail;
}

export function fetchEngineRecommendations(
  engineId: string,
  signal?: AbortSignal
): Promise<{ engine_id: string; total: number; recommendations: RecommendationRecord[] }> {
  return apiGet(
    `/api/v1/engines/${encodeURIComponent(engineId)}/recommendations`,
    signal
  );
}

export async function askAgent(payload: {
  engine_id: string;
  question: string;
  provider: "groq" | "gemini";
}): Promise<AskResponse> {
  const response = await fetch(`${API_BASE_URL}/api/v1/agent/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(`Ask failed (${response.status}): ${detail}`);
  }
  return (await response.json()) as AskResponse;
}

export { API_BASE_URL };
