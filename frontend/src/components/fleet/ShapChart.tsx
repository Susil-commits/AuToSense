import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { EngineExplanationResponse } from "@/lib/api";

interface ShapChartProps {
  explanation: EngineExplanationResponse;
}

export function ShapChart({ explanation }: ShapChartProps) {
  const chartData = [...explanation.top_features].reverse().map((item) => ({
    feature: item.feature,
    shap_value: item.shap_value,
    feature_value: item.feature_value,
    direction: item.direction,
  }));

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wider text-muted">
          SHAP RUL Contributions (top {explanation.top_features.length})
        </span>
        <div className="flex items-center gap-3 font-mono text-[10px] text-muted">
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-sm bg-status-warning" />
            lowers RUL
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="inline-block h-2 w-2 rounded-sm bg-accent" />
            raises RUL
          </span>
        </div>
      </div>

      <div className="h-[220px] w-full rounded border border-border bg-background/40 p-2">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 4, right: 16, left: 6, bottom: 4 }}
          >
            <CartesianGrid stroke="#1e2433" strokeDasharray="3 3" horizontal={false} />
            <XAxis
              type="number"
              stroke="#94a3b8"
              tick={{ fill: "#94a3b8", fontSize: 10, fontFamily: "JetBrains Mono" }}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="feature"
              width={92}
              stroke="#94a3b8"
              tick={{ fill: "#e8eaf0", fontSize: 10, fontFamily: "JetBrains Mono" }}
              tickLine={false}
            />
            <ReferenceLine x={0} stroke="#475569" />
            <Tooltip
              cursor={{ fill: "rgba(59, 130, 246, 0.08)" }}
              contentStyle={{
                backgroundColor: "#131722",
                borderColor: "#1e2433",
                borderRadius: "4px",
                fontSize: "11px",
                fontFamily: "JetBrains Mono",
              }}
              formatter={(value: number) => [
                `${value >= 0 ? "+" : ""}${value.toFixed(2)} cycles`,
                "SHAP",
              ]}
            />
            <Bar dataKey="shap_value" isAnimationActive={false} radius={[2, 2, 2, 2]}>
              {chartData.map((entry) => (
                <Cell
                  key={entry.feature}
                  fill={entry.shap_value < 0 ? "#f59e0b" : "#3b82f6"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <p className="rounded border border-border bg-background/50 px-3 py-2 text-xs text-foreground/90">
        {explanation.caption}
      </p>
    </div>
  );
}
