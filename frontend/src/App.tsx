import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpDown,
  Cpu,
  RefreshCw,
  Search,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { StatusBadge } from "@/components/fleet/StatusBadge";
import { TelemetryPanel } from "@/components/fleet/TelemetryPanel";

const KnowledgeSearchPanel = lazy(() =>
  import("@/components/knowledge/KnowledgeSearchPanel").then((m) => ({
    default: m.KnowledgeSearchPanel,
  }))
);

const InvestigatorPanel = lazy(() =>
  import("@/components/agent/InvestigatorPanel").then((m) => ({
    default: m.InvestigatorPanel,
  }))
);
import {
  API_BASE_URL,
  fetchEngines,
  fetchFleetSummary,
  type EngineListResponse,
  type EngineSummary,
  type FleetSummaryResponse,
} from "@/lib/api";
import { cn } from "@/lib/utils";

type SortKey =
  | "id"
  | "status"
  | "predicted_rul"
  | "health_index"
  | "last_cycle";
type SortDir = "asc" | "desc";

export default function App() {
  const [activeTab, setActiveTab] = useState<"fleet" | "investigator" | "knowledge">("fleet");
  const [summary, setSummary] = useState<FleetSummaryResponse | null>(null);
  const [data, setData] = useState<EngineListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  // Default to out-of-sample test fleet (100 scored engines)
  const [splitFilter, setSplitFilter] = useState<string>("test");
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("health_index");
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const loadFleet = useCallback(
    (signal?: AbortSignal) => {
      setLoading(true);
      setError(null);
      const splitParam = splitFilter === "all" ? undefined : splitFilter;
      const statusParam = statusFilter === "all" ? undefined : statusFilter;

      Promise.all([
        fetchFleetSummary({ split: splitParam }, signal),
        fetchEngines({ split: splitParam, status: statusParam }, signal),
      ])
        .then(([fleetSummary, engineList]) => {
          setSummary(fleetSummary);
          setData(engineList);
          setSelectedId((prev) => {
            if (prev && engineList.engines.some((e) => e.id === prev)) {
              return prev;
            }
            const firstCritical = engineList.engines.find(
              (e) => e.status === "critical"
            );
            return firstCritical?.id ?? engineList.engines[0]?.id ?? null;
          });
        })
        .catch((err: unknown) => {
          if ((err as Error).name === "AbortError") return;
          setSummary(null);
          setData(null);
          setError(
            (err as Error).message || "Unable to reach FastAPI backend."
          );
        })
        .finally(() => {
          setLoading(false);
        });
    },
    [splitFilter, statusFilter]
  );

  useEffect(() => {
    const controller = new AbortController();
    loadFleet(controller.signal);
    return () => controller.abort();
  }, [loadFleet]);

  const filteredEngines = useMemo(() => {
    const list: EngineSummary[] = data?.engines ?? [];
    const q = search.trim().toLowerCase();
    const matched = q
      ? list.filter(
          (e) =>
            e.id.toLowerCase().includes(q) ||
            e.dataset.toLowerCase().includes(q) ||
            e.status.toLowerCase().includes(q)
        )
      : list;

    return [...matched].sort((a, b) => {
      const mul = sortDir === "asc" ? 1 : -1;
      if (sortKey === "predicted_rul" || sortKey === "health_index") {
        const av = a[sortKey];
        const bv = b[sortKey];
        if (av === null && bv === null) return a.id.localeCompare(b.id);
        if (av === null) return 1;
        if (bv === null) return -1;
        return (av - bv) * mul;
      }
      if (sortKey === "last_cycle") return (a.last_cycle - b.last_cycle) * mul;
      return a[sortKey].localeCompare(b[sortKey]) * mul;
    });
  }, [data, search, sortKey, sortDir]);

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir(key === "last_cycle" ? "desc" : "asc");
    }
  };

  const renderRulCell = (engine: EngineSummary) => {
    if (engine.predicted_rul === null) {
      return <span className="text-muted">—</span>;
    }
    return engine.is_rul_capped
      ? `${Math.round(engine.predicted_rul)}+`
      : engine.predicted_rul.toFixed(1);
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border bg-surface">
        <div className="mx-auto flex max-w-[1520px] flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded border border-border bg-background text-accent">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-wide text-foreground">
                AutoSense AI
              </h1>
              <p className="font-mono text-[11px] text-muted">
                FLEET OPS CONSOLE · SPRINT 2 · NASA C-MAPSS FD001
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <nav className="flex items-center rounded border border-border bg-background p-0.5 font-mono text-xs">
              <button
                type="button"
                onClick={() => setActiveTab("fleet")}
                className={cn(
                  "rounded px-2.5 py-1 transition-colors",
                  activeTab === "fleet"
                    ? "bg-accent/20 text-foreground"
                    : "text-muted hover:text-foreground"
                )}
              >
                Fleet Ops
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("investigator")}
                className={cn(
                  "rounded px-2.5 py-1 transition-colors",
                  activeTab === "investigator"
                    ? "bg-accent/20 text-foreground"
                    : "text-muted hover:text-foreground"
                )}
              >
                AI Investigator
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("knowledge")}
                className={cn(
                  "rounded px-2.5 py-1 transition-colors",
                  activeTab === "knowledge"
                    ? "bg-accent/20 text-foreground"
                    : "text-muted hover:text-foreground"
                )}
              >
                Knowledge Base
              </button>
            </nav>
            <span className="hidden font-mono text-[11px] text-muted sm:inline">
              API: {API_BASE_URL}
            </span>
            <button
              type="button"
              onClick={() => loadFleet()}
              className="inline-flex items-center gap-1.5 rounded border border-border bg-background px-2.5 py-1.5 font-mono text-xs text-foreground transition-colors hover:border-accent"
            >
              <RefreshCw
                className={cn("h-3.5 w-3.5", loading && "animate-spin")}
              />
              Refresh
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1520px] space-y-5 px-6 py-6">
        {activeTab === "knowledge" ? (
          <Suspense
            fallback={
              <div className="rounded-md border border-border bg-surface p-8 text-center font-mono text-xs text-muted">
                Loading Knowledge Base panel…
              </div>
            }
          >
            <KnowledgeSearchPanel />
          </Suspense>
        ) : activeTab === "investigator" ? (
          <Suspense
            fallback={
              <div className="rounded-md border border-border bg-surface p-8 text-center font-mono text-xs text-muted">
                Loading AI Investigator panel…
              </div>
            }
          >
            <InvestigatorPanel />
          </Suspense>
        ) : (
        <>
        <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ● Healthy
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-status-healthy">
                {summary ? summary.healthy : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                {summary
                  ? `${summary.capped_rul_count} at 125+ cap`
                  : "loading summary"}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ▲ Warning
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-status-warning">
                {summary ? summary.warning : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                RUL &lt; 75 or Health &lt; 70
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ✕ Critical
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-status-critical">
                {summary ? summary.critical : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                RUL &lt; 30 or Health &lt; 40
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ○ Unscored
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-foreground">
                {summary ? summary.unscored : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                {summary
                  ? `${summary.scored}/${summary.total} scored`
                  : "awaiting summary"}
              </div>
            </CardContent>
          </Card>
        </section>

        {error && (
          <div className="flex items-start gap-3 rounded-md border border-status-critical/40 bg-status-critical/10 px-4 py-3 text-xs text-status-critical">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-semibold">
                Could not fetch fleet data from FastAPI
              </p>
              <p className="mt-0.5 font-mono opacity-90">{error}</p>
              <p className="mt-1 text-foreground/80">
                Verify Postgres is running, scoring has completed, and FastAPI is
                listening on <code className="font-mono">{API_BASE_URL}</code>.
              </p>
            </div>
          </div>
        )}

        <section className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <Card className="xl:col-span-6">
            <CardHeader className="gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <CardTitle>Fleet Registry</CardTitle>
                <p className="mt-0.5 font-mono text-[11px] text-muted">
                  {data
                    ? `${filteredEngines.length} of ${data.total} engines`
                    : "Waiting for API response"}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-muted" />
                  <input
                    type="text"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Filter ID…"
                    className="h-7 w-32 rounded border border-border bg-background pl-8 pr-2 font-mono text-xs text-foreground placeholder:text-muted focus:border-accent focus:outline-none"
                  />
                </div>
                <select
                  aria-label="Filter status"
                  value={statusFilter}
                  onChange={(e) => setStatusFilter(e.target.value)}
                  className="h-7 rounded border border-border bg-background px-2 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
                >
                  <option value="all">ALL STATUS</option>
                  <option value="critical">CRITICAL</option>
                  <option value="warning">WARNING</option>
                  <option value="healthy">HEALTHY</option>
                  <option value="unscored">UNSCORED</option>
                </select>
                <select
                  aria-label="Filter split"
                  value={splitFilter}
                  onChange={(e) => setSplitFilter(e.target.value)}
                  className="h-7 rounded border border-border bg-background px-2 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
                >
                  <option value="test">TEST (SCORED)</option>
                  <option value="all">ALL SPLITS</option>
                  <option value="train">TRAIN (REF)</option>
                </select>
              </div>
            </CardHeader>

            <CardContent className="p-0">
              <div className="max-h-[640px] overflow-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead className="sticky top-0 z-10 border-b border-border bg-surface-elevated">
                    <tr className="text-[11px] uppercase tracking-wider text-muted">
                      <th className="px-4 py-2.5 font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("id")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Engine ID
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="px-3 py-2.5 font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("status")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Status
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="px-3 py-2.5 text-right font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("predicted_rul")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          RUL
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="px-3 py-2.5 text-right font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("health_index")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Health
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("last_cycle")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Cycle
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                    </tr>
                  </thead>

                  <tbody className="divide-y divide-border">
                    {loading && !data && (
                      <tr>
                        <td
                          colSpan={5}
                          className="px-4 py-10 text-center font-mono text-xs text-muted"
                        >
                          Loading engines from /api/v1/engines…
                        </td>
                      </tr>
                    )}

                    {!loading && !error && filteredEngines.length === 0 && (
                      <tr>
                        <td
                          colSpan={5}
                          className="px-4 py-10 text-center font-mono text-xs text-muted"
                        >
                          No engines matched the current filter.
                        </td>
                      </tr>
                    )}

                    {filteredEngines.map((engine) => {
                      const selected = engine.id === selectedId;
                      return (
                        <tr
                          key={engine.id}
                          onClick={() => setSelectedId(engine.id)}
                          className={cn(
                            "cursor-pointer transition-colors",
                            selected
                              ? "bg-accent/10"
                              : "hover:bg-surface-elevated/70"
                          )}
                        >
                          <td className="px-4 py-2.5 font-mono font-medium text-foreground">
                            <span className="inline-flex items-center gap-2">
                              {selected && (
                                <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                              )}
                              {engine.id}
                            </span>
                          </td>
                          <td className="px-3 py-2.5">
                            <StatusBadge status={engine.status} />
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-foreground">
                            {renderRulCell(engine)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono text-foreground">
                            {engine.health_index !== null
                              ? `${engine.health_index.toFixed(1)}`
                              : "—"}
                          </td>
                          <td className="px-4 py-2.5 text-right font-mono text-muted">
                            {engine.last_cycle}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </CardContent>
          </Card>

          <div className="xl:col-span-6">
            <TelemetryPanel engineId={selectedId} />
          </div>
        </section>
        </>
        )}
      </main>
    </div>
  );
}
