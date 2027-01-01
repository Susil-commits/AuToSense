import type { EngineStatus } from "@/lib/api";

const STATUS_STROKE: Record<EngineStatus, string> = {
  healthy: "#22c55e",
  warning: "#f59e0b",
  critical: "#ef4444",
  unscored: "#94a3b8",
};

interface HealthGaugeProps {
  value: number;
  status: EngineStatus;
}

export function HealthGauge({ value, status }: HealthGaugeProps) {
  const clamped = Math.max(0, Math.min(100, value));
  const radius = 34;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference * (1 - clamped / 100);
  const stroke = STATUS_STROKE[status] ?? STATUS_STROKE.unscored;

  return (
    <div className="flex items-center gap-3">
      <div className="relative h-20 w-20 shrink-0">
        <svg viewBox="0 0 88 88" className="h-20 w-20 -rotate-90">
          <circle
            cx="44"
            cy="44"
            r={radius}
            fill="none"
            stroke="#1e2433"
            strokeWidth="7"
          />
          <circle
            cx="44"
            cy="44"
            r={radius}
            fill="none"
            stroke={stroke}
            strokeWidth="7"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={offset}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center font-mono">
          <span className="text-base font-semibold leading-none text-foreground">
            {clamped.toFixed(0)}
          </span>
          <span className="mt-0.5 text-[9px] text-muted">/100</span>
        </div>
      </div>
      <div className="min-w-0 font-mono text-[10px] leading-relaxed text-muted">
        <div className="text-foreground">HEALTH INDEX</div>
        <div>70% RUL · 30% anom</div>
      </div>
    </div>
  );
}
