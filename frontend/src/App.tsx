import { useCallback, useEffect, useMemo, useState } from "react";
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
import {
  API_BASE_URL,
  fetchEngines,
  type EngineListResponse,
  type EngineSummary,
} from "@/lib/api";
import { cn } from "@/lib/utils";

type SortKey = "id" | "last_cycle" | "split" | "status";
type SortDir = "asc" | "desc";

export default function App() {
  const [data, setData] = useState<EngineListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [splitFilter, setSplitFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [sortKey, setSortKey] = useState<SortKey>("id");
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const loadEngines = useCallback((signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    fetchEngines(
      splitFilter === "all" ? undefined : { split: splitFilter },
      signal
    )
      .then((res) => {
        setData(res);
        setSelectedId((prev) => {
          if (prev && res.engines.some((e) => e.id === prev)) return prev;
          return res.engines[0]?.id ?? null;
        });
      })
      .catch((err: unknown) => {
        if ((err as Error).name === "AbortError") return;
        setData(null);
        setError((err as Error).message || "Unable to reach FastAPI backend.");
      })
      .finally(() => {
        setLoading(false);
      });
  }, [splitFilter]);

  useEffect(() => {
    const controller = new AbortController();
    loadEngines(controller.signal);
    return () => controller.abort();
  }, [loadEngines]);

  const filteredEngines = useMemo(() => {
    const list: EngineSummary[] = data?.engines ?? [];
    const q = search.trim().toLowerCase();
    const matched = q
      ? list.filter(
          (e) =>
            e.id.toLowerCase().includes(q) ||
            e.dataset.toLowerCase().includes(q) ||
            e.split.toLowerCase().includes(q) ||
            e.status.toLowerCase().includes(q)
        )
      : list;

    return [...matched].sort((a, b) => {
      const mul = sortDir === "asc" ? 1 : -1;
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

  const counts = data?.counts_by_status ?? {
    healthy: 0,
    warning: 0,
    critical: 0,
    unscored: 0,
  };

  return (
    <div className="min-h-screen bg-background text-foreground">
      <header className="border-b border-border bg-surface">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded border border-border bg-background text-accent">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-wide text-foreground">
                AutoSense AI
              </h1>
              <p className="font-mono text-[11px] text-muted">
                FLEET OPS CONSOLE · SLICE 1 · NASA C-MAPSS FD001
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <span className="hidden font-mono text-[11px] text-muted sm:inline">
              API: {API_BASE_URL}
            </span>
            <button
              type="button"
              onClick={() => loadEngines()}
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

      <main className="mx-auto max-w-[1440px] space-y-5 px-6 py-6">
        <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ● Healthy
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-status-healthy">
                {data ? counts.healthy ?? 0 : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                scored engines
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ▲ Warning
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-status-warning">
                {data ? counts.warning ?? 0 : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                scored engines
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ✕ Critical
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-status-critical">
                {data ? counts.critical ?? 0 : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                scored engines
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-4">
              <div className="text-[11px] font-medium uppercase tracking-wider text-muted">
                ○ Unscored
              </div>
              <div className="mt-2 font-mono text-3xl font-semibold text-foreground">
                {data ? counts.unscored ?? 0 : "—"}
              </div>
              <div className="mt-1 font-mono text-[11px] text-muted">
                awaiting Sprint 2 ML
              </div>
            </CardContent>
          </Card>
        </section>

        {error && (
          <div className="flex items-start gap-3 rounded-md border border-status-critical/40 bg-status-critical/10 px-4 py-3 text-xs text-status-critical">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-semibold">
                Could not fetch engines from FastAPI
              </p>
              <p className="mt-0.5 font-mono opacity-90">{error}</p>
              <p className="mt-1 text-foreground/80">
                Verify Postgres is running, ETL has loaded FD001, and FastAPI is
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
                    className="h-7 w-36 rounded border border-border bg-background pl-8 pr-2 font-mono text-xs text-foreground placeholder:text-muted focus:border-accent focus:outline-none"
                  />
                </div>
                <select
                  aria-label="Filter split"
                  value={splitFilter}
                  onChange={(e) => setSplitFilter(e.target.value)}
                  className="h-7 rounded border border-border bg-background px-2 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
                >
                  <option value="all">ALL SPLITS</option>
                  <option value="train">TRAIN</option>
                  <option value="test">TEST</option>
                </select>
              </div>
            </CardHeader>

            <CardContent className="p-0">
              <div className="max-h-[520px] overflow-auto">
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
                      <th className="px-4 py-2.5 font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("split")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Split
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="px-4 py-2.5 font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("status")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Status
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        <button
                          type="button"
                          onClick={() => handleSort("last_cycle")}
                          className="inline-flex items-center gap-1 hover:text-foreground"
                        >
                          Last Cycle
                          <ArrowUpDown className="h-3 w-3" />
                        </button>
                      </th>
                    </tr>
                  </thead>

                  <tbody className="divide-y divide-border">
                    {loading && !data && (
                      <tr>
                        <td
                          colSpan={4}
                          className="px-4 py-10 text-center font-mono text-xs text-muted"
                        >
                          Loading engines from /api/v1/engines…
                        </td>
                      </tr>
                    )}

                    {!loading && !error && filteredEngines.length === 0 && (
                      <tr>
                        <td
                          colSpan={4}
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
                          <td className="px-4 py-2.5 font-mono uppercase text-muted">
                            {engine.split}
                          </td>
                          <td className="px-4 py-2.5">
                            <StatusBadge status={engine.status} />
                          </td>
                          <td className="px-4 py-2.5 text-right font-mono text-foreground">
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
      </main>
    </div>
  );
}
