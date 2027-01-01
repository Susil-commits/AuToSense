import { useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Activity, AlertCircle } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { StatusBadge } from "@/components/fleet/StatusBadge";
import { HealthGauge } from "@/components/fleet/HealthGauge";
import { ShapChart } from "@/components/fleet/ShapChart";
import {
  fetchEngineDetail,
  fetchEngineExplanation,
  fetchEnginePrediction,
  fetchEngineTelemetry,
  type EngineDetail,
  type EngineExplanationResponse,
  type EnginePredictionResponse,
  type EngineTelemetryResponse,
} from "@/lib/api";
import { cn } from "@/lib/utils";

// Non-status muted chart palette (status colors remain strictly reserved for health states)
const SERIES_COLORS = ["#60a5fa", "#a78bfa", "#38bdf8", "#cbd5e1", "#818cf8"];
const DEFAULT_PREFERRED_SENSORS = ["s3", "s4", "s11", "s2"];

function anomalyBand(score: number): {
  label: string;
  variant: "healthy" | "warning" | "critical";
} {
  if (score >= 0.7) return { label: "HIGH", variant: "critical" };
  if (score >= 0.4) return { label: "ELEVATED", variant: "warning" };
  return { label: "LOW", variant: "healthy" };
}

interface TelemetryPanelProps {
  engineId: string | null;
}

export function TelemetryPanel({ engineId }: TelemetryPanelProps) {
  const [detail, setDetail] = useState<EngineDetail | null>(null);
  const [prediction, setPrediction] = useState<EnginePredictionResponse | null>(
    null
  );
  const [explanation, setExplanation] =
    useState<EngineExplanationResponse | null>(null);
  const [telemetry, setTelemetry] = useState<EngineTelemetryResponse | null>(
    null
  );
  const [selectedSensors, setSelectedSensors] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!engineId) {
      setDetail(null);
      setPrediction(null);
      setExplanation(null);
      setTelemetry(null);
      setSelectedSensors([]);
      setError(null);
      return;
    }

    const controller = new AbortController();
    setLoading(true);
    setError(null);

    Promise.all([
      fetchEngineDetail(engineId, controller.signal),
      fetchEngineTelemetry(engineId, { limit: 1000 }, controller.signal),
      fetchEnginePrediction(engineId, controller.signal),
      fetchEngineExplanation(engineId, controller.signal),
    ])
      .then(([engDetail, engTelemetry, engPrediction, engExplanation]) => {
        setDetail(engDetail);
        setTelemetry(engTelemetry);
        setPrediction(engPrediction);
        setExplanation(engExplanation);
        const preferred = DEFAULT_PREFERRED_SENSORS.filter((s) =>
          engTelemetry.available_sensors.includes(s)
        );
        const fallback = engTelemetry.available_sensors.slice(0, 2);
        setSelectedSensors(preferred.length > 0 ? [preferred[0]] : fallback);
      })
      .catch((err: unknown) => {
        if ((err as Error).name === "AbortError") return;
        setError((err as Error).message || "Failed to load engine details.");
      })
      .finally(() => {
        setLoading(false);
      });

    return () => controller.abort();
  }, [engineId]);

  const chartData = useMemo(() => {
    if (!telemetry) return [];
    return telemetry.readings.map((r) => ({
      cycle: r.cycle,
      ...r.sensors,
    }));
  }, [telemetry]);

  const toggleSensor = (sensor: string) => {
    setSelectedSensors((prev) => {
      if (prev.includes(sensor)) {
        return prev.length > 1 ? prev.filter((s) => s !== sensor) : prev;
      }
      if (prev.length >= 4) return [...prev.slice(1), sensor];
      return [...prev, sensor];
    });
  };

  if (!engineId) {
    return (
      <Card className="h-full">
        <CardHeader>
          <CardTitle>Engine Detail &amp; Explainability</CardTitle>
        </CardHeader>
        <CardContent className="flex min-h-[420px] flex-col items-center justify-center text-center text-muted">
          <Activity className="mb-3 h-6 w-6 opacity-60" />
          <p className="text-sm font-medium text-foreground">
            Select an engine from the fleet table
          </p>
          <p className="mt-1 max-w-xs text-xs text-muted">
            Live predictions, SHAP attributions, and sensor telemetry load from
            FastAPI.
          </p>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="h-full">
      <CardHeader className="flex-row items-center justify-between space-y-0">
        <div>
          <CardTitle>Engine Detail &amp; Explainability</CardTitle>
          <div className="mt-1 flex items-center gap-2.5">
            <span className="font-mono text-base font-semibold text-foreground">
              {engineId}
            </span>
            {detail && <StatusBadge status={detail.status} />}
          </div>
        </div>
        {detail && (
          <div className="text-right font-mono text-[11px] text-muted">
            <div>
              SPLIT{" "}
              <span className="uppercase text-foreground">{detail.split}</span>
            </div>
            <div>
              LAST CYCLE{" "}
              <span className="text-foreground">{detail.last_cycle}</span>
            </div>
          </div>
        )}
      </CardHeader>

      <CardContent className="space-y-4">
        {loading && (
          <div className="flex min-h-[380px] items-center justify-center font-mono text-xs text-muted">
            Loading engine state, SHAP, and telemetry…
          </div>
        )}

        {error && !loading && (
          <div className="flex min-h-[200px] items-start gap-2.5 rounded border border-status-critical/40 bg-status-critical/10 p-3 text-xs text-status-critical">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-medium">Engine detail request failed</p>
              <p className="mt-0.5 font-mono opacity-90">{error}</p>
            </div>
          </div>
        )}

        {!loading && !error && telemetry && detail && (
          <>
            {prediction ? (
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
                <div className="rounded border border-border bg-background/60 p-3">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-muted">
                    RUL Estimate
                  </div>
                  <div className="mt-1.5 flex items-baseline gap-2">
                    <span className="font-mono text-2xl font-semibold text-foreground">
                      {prediction.rul_display}
                    </span>
                    <span className="font-mono text-[11px] text-muted">
                      cycles
                    </span>
                  </div>
                  <div className="mt-1 font-mono text-[10px] text-muted">
                    {prediction.is_rul_capped
                      ? "At 125-cycle training cap"
                      : `Model: ${prediction.model_version.split("-").slice(1, 3).join("-")}`}
                  </div>
                </div>

                <div className="rounded border border-border bg-background/60 p-3">
                  <div className="font-mono text-[10px] uppercase tracking-wider text-muted">
                    Anomaly Status
                  </div>
                  <div className="mt-2 flex items-center gap-2">
                    {(() => {
                      const band = anomalyBand(prediction.anomaly_score);
                      return <Badge variant={band.variant}>{band.label}</Badge>;
                    })()}
                  </div>
                  <div className="mt-2 font-mono text-[11px] text-muted">
                    Score:{" "}
                    <span className="text-foreground">
                      {prediction.anomaly_score.toFixed(3)}
                    </span>
                  </div>
                </div>

                <div className="flex items-center rounded border border-border bg-background/60 p-3">
                  <HealthGauge
                    value={prediction.health_index}
                    status={prediction.status}
                  />
                </div>
              </div>
            ) : (
              <div className="rounded border border-border bg-background/50 px-3 py-2.5 font-mono text-xs text-muted">
                No ML prediction stored for {detail.id} ({detail.split} reference
                trajectory kept unscored to avoid in-sample overfitting illusion).
              </div>
            )}

            {explanation && <ShapChart explanation={explanation} />}

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-wider text-muted">
                  Sensor Telemetry (select up to 4)
                </span>
                <span className="font-mono text-[10px] text-muted">
                  {telemetry.available_sensors.length} active sensors
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {telemetry.available_sensors.map((sensor) => {
                  const activeIdx = selectedSensors.indexOf(sensor);
                  const isActive = activeIdx !== -1;
                  return (
                    <button
                      key={sensor}
                      type="button"
                      onClick={() => toggleSensor(sensor)}
                      className={cn(
                        "inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] transition-colors",
                        isActive
                          ? "border-accent bg-accent/15 text-foreground"
                          : "border-border bg-background text-muted hover:border-foreground/30 hover:text-foreground"
                      )}
                    >
                      {isActive && (
                        <span
                          className="inline-block h-1.5 w-1.5 rounded-full"
                          style={{
                            backgroundColor:
                              SERIES_COLORS[activeIdx % SERIES_COLORS.length],
                          }}
                        />
                      )}
                      {sensor}
                    </button>
                  );
                })}
              </div>

              <div className="h-[220px] w-full rounded border border-border bg-background/40 p-2">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={chartData}
                    margin={{ top: 8, right: 12, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid stroke="#1e2433" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="cycle"
                      stroke="#94a3b8"
                      tick={{
                        fill: "#94a3b8",
                        fontSize: 10,
                        fontFamily: "JetBrains Mono",
                      }}
                      tickLine={false}
                    />
                    <YAxis
                      stroke="#94a3b8"
                      domain={["auto", "auto"]}
                      width={62}
                      tick={{
                        fill: "#94a3b8",
                        fontSize: 10,
                        fontFamily: "JetBrains Mono",
                      }}
                      tickLine={false}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#131722",
                        borderColor: "#1e2433",
                        borderRadius: "4px",
                        fontSize: "11px",
                        fontFamily: "JetBrains Mono",
                      }}
                      labelStyle={{ color: "#94a3b8" }}
                    />
                    {selectedSensors.map((sensor, idx) => (
                      <Line
                        key={sensor}
                        type="monotone"
                        dataKey={sensor}
                        name={sensor}
                        stroke={SERIES_COLORS[idx % SERIES_COLORS.length]}
                        strokeWidth={1.75}
                        dot={false}
                        isAnimationActive={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
