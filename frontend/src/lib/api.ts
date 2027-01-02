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

export { API_BASE_URL };
