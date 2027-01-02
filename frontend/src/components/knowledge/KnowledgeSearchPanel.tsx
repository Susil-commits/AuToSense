import { useEffect, useState } from "react";
import { BookOpen, ExternalLink, Search } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  fetchKnowledgeDocuments,
  searchKnowledge,
  type KnowledgeDocumentsResponse,
  type KnowledgeSearchResponse,
  type RetrievalStage,
} from "@/lib/api";

export function KnowledgeSearchPanel() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RetrievalStage>("hybrid_rerank");
  const [results, setResults] = useState<KnowledgeSearchResponse | null>(null);
  const [docs, setDocs] = useState<KnowledgeDocumentsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    fetchKnowledgeDocuments(controller.signal)
      .then(setDocs)
      .catch(() => {
        // Handled cleanly if DB/API is offline
      });
    return () => controller.abort();
  }, []);

  const runSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (trimmed.length < 2) return;
    setLoading(true);
    setError(null);
    searchKnowledge(trimmed, mode, 5)
      .then(setResults)
      .catch((err: unknown) => {
        setResults(null);
        setError((err as Error).message || "Knowledge search failed.");
      })
      .finally(() => setLoading(false));
  };

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader className="gap-2 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <BookOpen className="h-3.5 w-3.5" />
              RAG Knowledge Search
            </CardTitle>
            <p className="mt-0.5 font-mono text-[11px] text-muted">
              {docs
                ? `${docs.total} verified open-license documents indexed`
                : "pgvector hybrid retrieval + cross-encoder reranking (no LLM)"}
            </p>
          </div>
        </CardHeader>

        <CardContent className="space-y-4">
          <form onSubmit={runSearch} className="flex flex-wrap gap-2">
            <div className="relative min-w-[240px] flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-2.5 h-4 w-4 text-muted" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Ask about HPC degradation, C-MAPSS RUL, sensor normalization…"
                className="h-9 w-full rounded border border-border bg-background pl-9 pr-3 text-xs text-foreground placeholder:text-muted focus:border-accent focus:outline-none"
              />
            </div>

            <select
              aria-label="Retrieval stage"
              value={mode}
              onChange={(e) => setMode(e.target.value as RetrievalStage)}
              className="h-9 rounded border border-border bg-background px-2.5 font-mono text-xs text-foreground focus:border-accent focus:outline-none"
            >
              <option value="hybrid_rerank">HYBRID + RERANK</option>
              <option value="hybrid_rrf">HYBRID (RRF)</option>
              <option value="vector">VECTOR ONLY</option>
              <option value="text">TEXT ONLY (FTS)</option>
            </select>

            <button
              type="submit"
              disabled={loading || query.trim().length < 2}
              className="h-9 rounded border border-accent bg-accent/15 px-4 font-mono text-xs font-medium text-foreground transition-colors hover:bg-accent/25 disabled:opacity-50"
            >
              {loading ? "Searching…" : "Search"}
            </button>
          </form>

          {error && (
            <div className="rounded border border-status-critical/40 bg-status-critical/10 px-3 py-2 font-mono text-xs text-status-critical">
              {error}
            </div>
          )}

          {results && (
            <div className="space-y-3">
              <div className="font-mono text-[11px] text-muted">
                {results.total_results} results · stage={results.mode}
              </div>

              {results.results.map((hit, idx) => (
                <div
                  key={hit.chunk_id}
                  className="space-y-2 rounded border border-border bg-background/50 p-3.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0">
                      <a
                        href={hit.source_url}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1.5 text-xs font-semibold text-foreground hover:text-accent"
                      >
                        <span className="font-mono text-muted">#{idx + 1}</span>
                        <span>{hit.document_title}</span>
                        <ExternalLink className="h-3 w-3 shrink-0" />
                      </a>
                      <div className="mt-1 flex flex-wrap items-center gap-2 font-mono text-[10px] text-muted">
                        <span>PAGE {hit.page}</span>
                        <Badge>{hit.license}</Badge>
                        <Badge>{hit.retrieval_stage}</Badge>
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-2 font-mono text-[10px] text-muted">
                      {hit.vector_score !== null && (
                        <span>
                          vec=<span className="text-foreground">{hit.vector_score.toFixed(3)}</span>
                        </span>
                      )}
                      {hit.text_score !== null && (
                        <span>
                          fts=<span className="text-foreground">{hit.text_score.toFixed(3)}</span>
                        </span>
                      )}
                      {hit.rrf_score !== null && (
                        <span>
                          rrf=<span className="text-foreground">{hit.rrf_score.toFixed(4)}</span>
                        </span>
                      )}
                      {hit.rerank_score !== null && (
                        <span>
                          rerank=
                          <span className="text-foreground">{hit.rerank_score.toFixed(3)}</span>
                        </span>
                      )}
                    </div>
                  </div>

                  <p className="text-xs leading-relaxed text-foreground/85">
                    {hit.chunk_text.length > 520
                      ? `${hit.chunk_text.slice(0, 520)}…`
                      : hit.chunk_text}
                  </p>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {docs && docs.documents.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Indexed Sources ({docs.total})</CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="max-h-[300px] overflow-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 border-b border-border bg-surface-elevated text-[10px] uppercase tracking-wider text-muted">
                  <tr>
                    <th className="px-4 py-2 font-medium">Title</th>
                    <th className="px-3 py-2 font-medium">License</th>
                    <th className="px-3 py-2 text-right font-medium">Pages</th>
                    <th className="px-4 py-2 text-right font-medium">Chunks</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {docs.documents.map((d) => (
                    <tr key={d.id} className="hover:bg-surface-elevated/60">
                      <td className="px-4 py-2 text-foreground">
                        <a
                          href={d.source_url}
                          target="_blank"
                          rel="noreferrer"
                          className="hover:text-accent"
                        >
                          {d.title}
                        </a>
                      </td>
                      <td className="px-3 py-2">
                        <Badge>{d.license}</Badge>
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-muted">
                        {d.page_count}
                      </td>
                      <td className="px-4 py-2 text-right font-mono text-foreground">
                        {d.chunk_count}
                      </td>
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
