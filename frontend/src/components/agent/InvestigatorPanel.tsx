import { useEffect, useState } from "react";
import { Bot, Check, ChevronRight, MessageSquare, Play, ShieldAlert } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { RecommendationCard } from "@/components/agent/RecommendationCard";
import {
  askAgent,
  fetchEngineRecommendations,
  fetchEngines,
  streamInvestigate,
  submitAgentApproval,
  type AgentStep,
  type AskResponse,
  type EngineSummary,
  type RecommendationRecord,
} from "@/lib/api";

const NODE_LABELS: Record<string, string> = {
  load_facts: "Facts loaded",
  apply_rules: "Rules applied",
  retrieve_context: "Research retrieved",
  draft_explanation: "Explanation drafted",
  validate: "Validation checked",
  human_approval: "Human approval",
  finalize: "Finalized",
};

export function InvestigatorPanel() {
  const [engines, setEngines] = useState<EngineSummary[]>([]);
  const [engineId, setEngineId] = useState("FD001-T020");
  const [provider, setProvider] = useState<"groq" | "gemini">("groq");
  const [running, setRunning] = useState(false);
  const [steps, setSteps] = useState<AgentStep[]>([]);
  const [runStatus, setRunStatus] = useState<string | null>(null);
  const [activeRec, setActiveRec] = useState<RecommendationRecord | null>(null);
  const [history, setHistory] = useState<RecommendationRecord[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [approving, setApproving] = useState(false);

  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [askResult, setAskResult] = useState<AskResponse | null>(null);
  const [askError, setAskError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchEngines({ split: "test" }, controller.signal)
      .then((res) => {
        setEngines(res.engines);
        if (res.engines.length > 0 && !res.engines.some((e) => e.id === engineId)) {
          setEngineId(res.engines[0].id);
        }
      })
      .catch(() => {
        // surfaced cleanly on run
      });
    return () => controller.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadHistory = (eid: string) => {
    fetchEngineRecommendations(eid)
      .then((res) => setHistory(res.recommendations))
      .catch(() => setHistory([]));
  };

  useEffect(() => {
    loadHistory(engineId);
  }, [engineId]);

  const handleInvestigate = async () => {
    setRunning(true);
    setSteps([]);
    setRunStatus("running");
    setActiveRec(null);
    setError(null);
    setAskResult(null);

    try {
      await streamInvestigate(engineId, provider, (eventType, payload) => {
        if (eventType === "node_end" && payload.step) {
          setSteps((prev) => [...prev, payload.step as AgentStep]);
        } else if (eventType === "awaiting_approval") {
          setRunStatus("awaiting_approval");
        } else if (eventType === "complete") {
          setRunStatus(String(payload.status ?? "completed"));
          const detail = payload.detail as
            | { recommendation?: RecommendationRecord | null; steps?: AgentStep[] }
            | undefined;
          if (detail?.recommendation) setActiveRec(detail.recommendation);
          loadHistory(engineId);
        } else if (eventType === "error") {
          setRunStatus("failed");
          setError(String(payload.message ?? "Investigation error"));
        }
      });
    } catch (err) {
      setRunStatus("failed");
      setError((err as Error).message || "SSE stream failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleApproval = async (
    decision: "approve" | "reject" | "edit",
    reviewer: string,
    notes: string
  ) => {
    if (!activeRec) return;
    setApproving(true);
    try {
      const updated = await submitAgentApproval(activeRec.run_id, {
        decision,
        reviewer,
        notes,
      });
      setRunStatus(updated.run.status);
      setSteps(updated.steps);
      if (updated.recommendation) setActiveRec(updated.recommendation);
      loadHistory(engineId);
    } finally {
      setApproving(false);
    }
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    if (question.trim().length < 2) return;
    setAsking(true);
    setAskError(null);
    try {
      const res = await askAgent({
        engine_id: engineId,
        question: question.trim(),
        provider,
      });
      setAskResult(res);
    } catch (err) {
      setAskError((err as Error).message || "Follow-up query failed.");
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader className="gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Bot className="h-3.5 w-3.5" />
              AI Investigator (LangGraph + SSE)
            </CardTitle>
            <p className="mt-0.5 font-mono text-[11px] text-muted">
              Deterministic rules set triage tier · LLM explains Facts only · HITL approval on high tiers
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Select engine"
              value={engineId}
              onChange={(e) => setEngineId(e.target.value)}
              className="h-8 rounded border border-border bg-background px-2 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
            >
              {engines.length === 0 ? (
                <option value={engineId}>{engineId}</option>
              ) : (
                engines.map((e) => (
                  <option key={e.id} value={e.id}>
                    {e.id} ({e.status})
                  </option>
                ))
              )}
            </select>

            <select
              aria-label="Select LLM provider"
              value={provider}
              onChange={(e) => setProvider(e.target.value as "groq" | "gemini")}
              className="h-8 rounded border border-border bg-background px-2 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
            >
              <option value="groq">GROQ</option>
              <option value="gemini">GEMINI</option>
            </select>

            <button
              type="button"
              disabled={running}
              onClick={handleInvestigate}
              className="inline-flex h-8 items-center gap-1.5 rounded border border-accent bg-accent/15 px-3 font-mono text-xs font-medium text-foreground hover:bg-accent/25 disabled:opacity-50"
            >
              <Play className="h-3 w-3" />
              {running ? "Investigating…" : "Run Investigation"}
            </button>
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          {error && (
            <div className="rounded border border-status-critical/40 bg-status-critical/10 px-3 py-2 font-mono text-xs text-status-critical">
              {error}
            </div>
          )}

          <div className="rounded border border-border bg-background/50 p-3">
            <div className="mb-2 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-muted">
              <span>Live Execution Trace</span>
              {runStatus && <Badge>{runStatus}</Badge>}
            </div>

            {steps.length === 0 && !running && (
              <p className="font-mono text-xs text-muted">
                Click &ldquo;Run Investigation&rdquo; to stream LangGraph node events over SSE.
              </p>
            )}

            <div className="space-y-1.5 font-mono text-xs">
              {steps.map((s, idx) => (
                <div
                  key={`${s.node}-${idx}`}
                  className="flex flex-wrap items-start justify-between gap-2 rounded border border-border/70 bg-surface/60 px-2.5 py-1.5"
                >
                  <div className="flex items-start gap-2">
                    {s.status === "error" || s.status === "fallback" ? (
                      <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-warning" />
                    ) : (
                      <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-status-healthy" />
                    )}
                    <div>
                      <span className="font-semibold text-foreground">
                        {NODE_LABELS[s.node] ?? s.node}
                      </span>
                      <div className="text-[11px] text-muted">{s.output_summary}</div>
                    </div>
                  </div>
                  <div className="text-[10px] text-muted">
                    {s.latency_ms}ms
                    {s.tokens_in !== null && s.tokens_out !== null
                      ? ` · ${s.tokens_in}/${s.tokens_out} tok`
                      : ""}
                  </div>
                </div>
              ))}

              {running && (
                <div className="flex items-center gap-2 px-2.5 py-1 text-accent">
                  <ChevronRight className="h-3.5 w-3.5 animate-pulse" />
                  <span>Executing next node…</span>
                </div>
              )}

              {runStatus === "awaiting_approval" && (
                <div className="flex items-center gap-2 px-2.5 py-1 text-status-warning">
                  <ShieldAlert className="h-3.5 w-3.5" />
                  <span>Paused at LangGraph interrupt — awaiting human approval below.</span>
                </div>
              )}
            </div>
          </div>

          {/* Follow-up Question Box (Router path) */}
          <form onSubmit={handleAsk} className="space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-muted">
              <MessageSquare className="h-3.5 w-3.5" />
              Follow-Up Question (Router)
            </div>
            <div className="flex flex-wrap gap-2">
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Why was this tier assigned? / What does research say? / Test out-of-scope…"
                className="h-8 min-w-[240px] flex-1 rounded border border-border bg-background px-3 text-xs text-foreground placeholder:text-muted focus:border-accent focus:outline-none"
              />
              <button
                type="submit"
                disabled={asking || question.trim().length < 2}
                className="h-8 rounded border border-accent bg-accent/15 px-3 font-mono text-xs text-foreground hover:bg-accent/25 disabled:opacity-50"
              >
                {asking ? "Asking…" : "Ask"}
              </button>
            </div>
            {askError && (
              <div className="font-mono text-xs text-status-critical">{askError}</div>
            )}
            {askResult && (
              <div className="space-y-1.5 rounded border border-border bg-background/50 p-3 text-xs">
                <div className="flex flex-wrap items-center gap-2 font-mono text-[10px]">
                  <Badge>intent: {askResult.intent}</Badge>
                  {askResult.refused && <Badge variant="warning">REFUSED</Badge>}
                  <Badge>
                    {askResult.validation.passed ? "validated" : "template fallback"}
                  </Badge>
                  <span className="text-muted">
                    {askResult.provider} · {askResult.model}
                  </span>
                </div>
                <p className="leading-relaxed text-foreground/90">{askResult.answer}</p>
              </div>
            )}
          </form>
        </CardContent>
      </Card>

      {activeRec && (
        <RecommendationCard
          rec={activeRec}
          onApprove={handleApproval}
          submitting={approving}
        />
      )}

      {history.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>
              Recommendation &amp; Approval History ({engineId}: {history.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="max-h-[260px] overflow-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 border-b border-border bg-surface-elevated font-mono text-[10px] uppercase text-muted">
                  <tr>
                    <th className="px-4 py-2 font-medium">Run ID</th>
                    <th className="px-3 py-2 font-medium">Tier</th>
                    <th className="px-3 py-2 font-medium">Approval</th>
                    <th className="px-3 py-2 font-medium">Reviewer</th>
                    <th className="px-4 py-2 font-medium">Provider</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border font-mono">
                  {history.map((h) => (
                    <tr
                      key={h.run_id}
                      onClick={() => setActiveRec(h)}
                      className="cursor-pointer hover:bg-surface-elevated/60"
                    >
                      <td className="px-4 py-2 text-foreground">{h.run_id}</td>
                      <td className="px-3 py-2">{h.tier}</td>
                      <td className="px-3 py-2">
                        <Badge>{h.approval_status}</Badge>
                      </td>
                      <td className="px-3 py-2 text-muted">{h.reviewer ?? "—"}</td>
                      <td className="px-4 py-2 text-muted">{h.provider ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
