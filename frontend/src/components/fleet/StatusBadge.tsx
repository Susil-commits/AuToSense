import { Badge } from "@/components/ui/badge";
import type { EngineStatus } from "@/lib/api";

const STATUS_META: Record<EngineStatus, { glyph: string; label: string }> = {
  healthy: { glyph: "●", label: "HEALTHY" },
  warning: { glyph: "▲", label: "WARNING" },
  critical: { glyph: "✕", label: "CRITICAL" },
  unscored: { glyph: "○", label: "UNSCORED" },
};

export function StatusBadge({ status }: { status: EngineStatus }) {
  const meta = STATUS_META[status] ?? STATUS_META.unscored;
  return (
    <Badge variant={status}>
      <span aria-hidden="true" className="text-[10px] leading-none">
        {meta.glyph}
      </span>
      <span>{meta.label}</span>
    </Badge>
  );
}
