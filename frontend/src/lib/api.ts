export type EngineStatus = "healthy" | "warning" | "critical" | "unscored";
export type EngineSplit = "train" | "test";

export interface EngineSummary {
  id: string;
  dataset: string;
  split: EngineSplit;
  unit_id: number;
  status: EngineStatus;
  last_cycle: number;
}

export interface EngineListResponse {
  engines: EngineSummary[];
  total: number;
  counts_by_status: Record<string, number>;
}

export interface EngineDetail extends EngineSummary {
  reading_count: number;
  active_sensors: string[];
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

export function fetchHealth(signal?: AbortSignal): Promise<{ status: string }> {
  return apiGet<{ status: string }>("/health", signal);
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

export { API_BASE_URL };
