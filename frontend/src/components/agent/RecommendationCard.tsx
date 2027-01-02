import { useState } from "react";
import { CheckCircle2, ExternalLink, ShieldAlert, XCircle } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import type { ActionTier, RecommendationRecord } from "@/lib/api";

const TIER_BADGE_VARIANT: Record<
  ActionTier,
  "healthy" | "warning" | "critical" | "default"
> = {
  MONITOR: "healthy",
  INCREASED_MONITORING: "warning",
  SCHEDULE_INSPECTION: "warning",
  URGENT_REVIEW: "critical",
};

interface RecommendationCardProps {
  rec: RecommendationRecord;
  onApprove?: (decision: "approve" | "reject" | "edit", reviewer: string, notes: string) => Promise<void>;
  submitting?: boolean;
}

export function RecommendationCard({
  rec,
  onApprove,
  submitting = false,
}: RecommendationCardProps) {
  const [reviewer, setReviewer] = useState("lead_engineer");
  const [notes, setNotes] = useState("");
  const [actionError, setActionError] = useState<string | null>(null);

  const handleDecision = async (decision: "approve" | "reject" | "edit") => {
    if (!onApprove) return;
    setActionError(null);
    try {
      await onApprove(decision, reviewer.trim() || "operator", notes.trim());
      setNotes("");
    } catch (err) {
      setActionError((err as Error).message || "Approval action failed.");
    }
  };

  return (
    <Card>
      <CardHeader className="gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <CardTitle>Maintenance Recommendation (Internal Triage)</CardTitle>
          <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-xs">
            <span className="font-semibold text-foreground">{rec.engine_id}</span>
            <Badge variant={TIER_BADGE_VARIANT[rec.tier]}>{rec.tier}</Badge>
            <Badge>{rec.approval_status}</Badge>
          </div>
        </div>
        <div className="text-right font-mono text-[10px] text-muted">
          <div>RUN {rec.run_id}</div>
          <div>
            {rec.provider ?? "—"} · {rec.model ?? "—"}
          </div>
        </div>
      </CardHeader>

      <CardContent className="space-y-4 text-xs">
        <p className="leading-relaxed text-foreground">{rec.explanation.risk_summary}</p>

        {/* Honest confidence display: NO fake percentage */}
        <div className="grid grid-cols-1 gap-2 rounded border border-border bg-background/50 p-3 font-mono text-[11px] sm:grid-cols-3">
          <div>
            <div className="text-[10px] uppercase text-muted">Rule Strength</div>
            <div className="mt-0.5 text-foreground">{rec.rule_strength}</div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-muted">Validation Status</div>
            <div className="mt-0.5 flex items-center gap-1.5 text-foreground">
              {rec.validation.passed ? (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5 text-status-healthy" />
                  <span>PASSED</span>
                </>
              ) : (
                <>
                  <ShieldAlert className="h-3.5 w-3.5 text-status-warning" />
                  <span>
                    {rec.validation.used_template_fallback ? "TEMPLATE FALLBACK" : "FAILED"}
                  </span>
                </>
              )}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase text-muted">Triggered Rules</div>
            <div className="mt-0.5 text-foreground">
              {rec.triggered_rules.map((r) => r.rule_id).join(", ")}
            </div>
          </div>
        </div>

        {/* Key Drivers */}
        <div className="space-y-1.5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
            Key Drivers
          </div>
          {rec.explanation.key_drivers.length === 0 ? (
            <p className="font-mono text-[11px] text-muted">No drivers cited.</p>
          ) : (
            <ul className="space-y-1.5">
              {rec.explanation.key_drivers.map((d, idx) => (
                <li
                  key={idx}
                  className="rounded border border-border bg-background/40 px-3 py-2 text-foreground/90"
                >
                  <div>{d.statement}</div>
                  {d.fact_ids.length > 0 && (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {d.fact_ids.map((fid) => (
                        <Badge key={fid}>{fid}</Badge>
                      ))}
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Research Context (explicitly NOT labeled maintenance manual) */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wider text-muted">
              Research Context (not a maintenance manual)
            </span>
          </div>
          {rec.research_context.length === 0 ? (
            <p className="font-mono text-[11px] text-muted">No research chunks attached.</p>
          ) : (
            <div className="space-y-1.5">
              {rec.research_context.map((chunk) => (
                <div
                  key={chunk.chunk_id}
                  className="rounded border border-border bg-background/40 px-3 py-2"
                >
                  <a
                    href={chunk.source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 font-medium text-foreground hover:text-accent"
                  >
                    <span>{chunk.document_title}</span>
                    <ExternalLink className="h-3 w-3 shrink-0" />
                  </a>
                  <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-muted">
                    <Badge>{chunk.chunk_id}</Badge>
                    <span>PAGE {chunk.page}</span>
                    <Badge>{chunk.license}</Badge>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Caveats */}
        <div className="space-y-1.5">
          <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
            Caveats &amp; Model Uncertainty
          </div>
          <ul className="list-disc space-y-1 pl-4 text-foreground/85">
            {rec.explanation.caveats.map((c, idx) => (
              <li key={idx}>{c}</li>
            ))}
          </ul>
        </div>

        {/* Human Approval Controls */}
        {rec.approval_status === "pending" && onApprove && (
          <div className="space-y-2.5 rounded border border-status-warning/40 bg-status-warning/5 p-3">
            <div className="font-mono text-[11px] font-semibold uppercase text-status-warning">
              ▲ Human Approval Required (Tier &gt;= SCHEDULE_INSPECTION)
            </div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              <input
                type="text"
                value={reviewer}
                onChange={(e) => setReviewer(e.target.value)}
                placeholder="Reviewer ID"
                className="h-8 rounded border border-border bg-background px-2.5 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
              />
              <input
                type="text"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Approval / edit notes…"
                className="h-8 rounded border border-border bg-background px-2.5 text-xs text-foreground focus:border-accent focus:outline-none sm:col-span-2"
              />
            </div>
            {actionError && (
              <div className="flex items-center gap-1.5 font-mono text-[11px] text-status-critical">
                <XCircle className="h-3.5 w-3.5" />
                {actionError}
              </div>
            )}
            <div className="flex flex-wrap gap-2 font-mono text-xs">
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleDecision("approve")}
                className="rounded border border-status-healthy/50 bg-status-healthy/15 px-3 py-1.5 text-status-healthy hover:bg-status-healthy/25 disabled:opacity-50"
              >
                Approve
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleDecision("edit")}
                className="rounded border border-accent/50 bg-accent/15 px-3 py-1.5 text-foreground hover:bg-accent/25 disabled:opacity-50"
              >
                Edit with Notes
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleDecision("reject")}
                className="rounded border border-status-critical/50 bg-status-critical/15 px-3 py-1.5 text-status-critical hover:bg-status-critical/25 disabled:opacity-50"
              >
                Reject
              </button>
            </div>
          </div>
        )}

        {rec.reviewer && (
          <div className="rounded border border-border bg-background/40 px-3 py-2 font-mono text-[11px] text-muted">
            Reviewed as <span className="uppercase text-foreground">{rec.approval_status}</span> by{" "}
            <span className="text-foreground">{rec.reviewer}</span>
            {rec.reviewed_at ? ` at ${rec.reviewed_at}` : ""}
            {rec.review_notes ? ` — "${rec.review_notes}"` : ""}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
