"use client";

import {
  AlertCircle,
  BookOpenCheck,
  GitCompare,
  Globe,
  MessageSquareText,
  Send,
  Sparkles,
  Square,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth, fetchPapers, streamResearchQuery } from "@/lib/api";
import type {
  AgentNodeName,
  AgentStepState,
  FinalReportPayload,
  HealthStatus,
  PaperMetadata,
  ResearchMode,
  RetryEvent,
  SourceCitationRef,
  ToolCallTrace,
} from "@/lib/types";
import { AgentTrace } from "./AgentTrace";
import { ConfigBanner } from "./ConfigBanner";
import { ReportViewer } from "./ReportViewer";
import { SidebarLibrary } from "./SidebarLibrary";
import { SourceDrawer } from "./SourceDrawer";

const INITIAL_STEPS: AgentStepState[] = [
  { node: "planner_agent", label: "Planner", status: "idle", attempt: 1, toolCalls: [] },
  { node: "retriever_agent", label: "Retriever", status: "idle", attempt: 1, toolCalls: [] },
  { node: "analyst_agent", label: "Analyst", status: "idle", attempt: 1, toolCalls: [] },
  { node: "synthesizer_agent", label: "Synthesizer", status: "idle", attempt: 1, toolCalls: [] },
  { node: "critic_agent", label: "Critic", status: "idle", attempt: 1, toolCalls: [] },
];

const MODE_OPTIONS: Array<{
  value: ResearchMode;
  label: string;
  icon: typeof Sparkles;
}> = [
  { value: "auto", label: "Auto", icon: Sparkles },
  { value: "qa", label: "Ask", icon: MessageSquareText },
  { value: "compare", label: "Compare", icon: GitCompare },
  { value: "literature_review", label: "Literature Review", icon: BookOpenCheck },
  { value: "discover", label: "Discover", icon: Globe },
];

const STARTER_PROMPTS = [
  "Summarize the core methodology, datasets, and quantitative results across the indexed papers.",
  "Compare the strengths, trade-offs, and limitations of these approaches in a side-by-side table.",
  "Synthesize the main research gaps and open problems suggested by this literature.",
];

export function ResearchWorkspace() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [papers, setPapers] = useState<PaperMetadata[]>([]);
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<ResearchMode>("auto");
  const [includeArxiv, setIncludeArxiv] = useState(true);

  const [isRunning, setIsRunning] = useState(false);
  const [steps, setSteps] = useState<AgentStepState[]>(INITIAL_STEPS);
  const [retries, setRetries] = useState<RetryEvent[]>([]);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [report, setReport] = useState<FinalReportPayload | null>(null);
  const [activeCitation, setActiveCitation] = useState<SourceCitationRef | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const loadBackendState = useCallback(async () => {
    try {
      const [h, p] = await Promise.all([fetchHealth(), fetchPapers()]);
      setHealth(h);
      setPapers(p);
      setSelectedPaperIds((prev) =>
        prev.filter((id) => p.some((paper) => paper.paper_id === id))
      );
      setBackendError(null);
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Failed to connect.");
    }
  }, []);

  useEffect(() => {
    void loadBackendState();
  }, [loadBackendState]);

  const handleToggleSelectPaper = (paperId: string) => {
    setSelectedPaperIds((prev) =>
      prev.includes(paperId) ? prev.filter((id) => id !== paperId) : [...prev, paperId]
    );
  };

  const resetTrace = () => {
    setSteps(INITIAL_STEPS.map((s) => ({ ...s, toolCalls: [] })));
    setRetries([]);
    setStreamError(null);
    setReport(null);
    setActiveCitation(null);
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setIsRunning(false);
  };

  const handleRun = async (overrideQuery?: string) => {
    const effectiveQuery = (overrideQuery ?? query).trim();
    if (!effectiveQuery || isRunning) return;
    if (overrideQuery) setQuery(overrideQuery);

    resetTrace();
    setIsRunning(true);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamResearchQuery(
        {
          query: effectiveQuery,
          mode,
          paper_ids: selectedPaperIds.length > 0 ? selectedPaperIds : undefined,
          include_arxiv: includeArxiv,
        },
        ({ event, data }) => {
          if (event === "step_start") {
            const node = data.node as AgentNodeName;
            const attempt = Number(data.attempt ?? 1);
            setSteps((prev) =>
              prev.map((s) =>
                s.node === node ? { ...s, status: "running", attempt } : s
              )
            );
          } else if (event === "tool_call") {
            const node = data.node as AgentNodeName;
            const tc: ToolCallTrace = {
              node,
              tool: String(data.tool ?? ""),
              input: String(data.input ?? ""),
              output_summary: String(data.output_summary ?? ""),
            };
            setSteps((prev) =>
              prev.map((s) =>
                s.node === node ? { ...s, toolCalls: [...s.toolCalls, tc] } : s
              )
            );
          } else if (event === "step_end") {
            const node = data.node as AgentNodeName;
            const latencyMs = Number(data.latency_ms ?? 0);
            const output = (data.output ?? {}) as Record<string, unknown>;
            setSteps((prev) =>
              prev.map((s) =>
                s.node === node
                  ? { ...s, status: "done", latencyMs, output }
                  : s
              )
            );
          } else if (event === "retry_triggered") {
            const retryItem: RetryEvent = {
              retry_count: Number(data.retry_count ?? 1),
              target_node: String(data.target_node ?? "synthesizer_agent"),
              reason: String(data.reason ?? "Critic requested revision"),
              groundedness_score: Number(data.groundedness_score ?? 0),
              targeted_requery: String(data.targeted_requery ?? ""),
            };
            setRetries((prev) => [...prev, retryItem]);
            setSteps((prev) =>
              prev.map((s) =>
                s.node === "critic_agent" ? { ...s, status: "retry" } : s
              )
            );
          } else if (event === "final_report") {
            setReport(data as unknown as FinalReportPayload);
            setSteps((prev) =>
              prev.map((s) =>
                s.node === "critic_agent" ? { ...s, status: "done" } : s
              )
            );
          } else if (event === "error") {
            setStreamError(String(data.message ?? "Workflow error occurred."));
            setSteps((prev) =>
              prev.map((s) =>
                s.status === "running" ? { ...s, status: "error" } : s
              )
            );
          }
        },
        controller.signal
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setStreamError(err instanceof Error ? err.message : "Stream failed.");
      }
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-50 lg:flex-row">
      <SidebarLibrary
        papers={papers}
        selectedPaperIds={selectedPaperIds}
        onToggleSelectPaper={handleToggleSelectPaper}
        onPapersChanged={loadBackendState}
        health={health}
      />

      {/* Center Research Workspace */}
      <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto max-w-4xl space-y-5">
          <ConfigBanner health={health} backendError={backendError} />

          {/* Header & composer */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-bold tracking-tight text-slate-900">
                  Research Workspace
                </h2>
                <p className="text-xs text-slate-500">
                  LangGraph multi-agent synthesis with hybrid BM25 + vector RRF and
                  Critic fact-checking.
                </p>
              </div>
              <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700">
                <input
                  type="checkbox"
                  checked={includeArxiv}
                  onChange={(e) => setIncludeArxiv(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                />
                Fallback to live arXiv
              </label>
            </div>

            <textarea
              rows={3}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  void handleRun();
                }
              }}
              placeholder="Ask a research question, compare indexed papers, or request a literature review..."
              className="w-full resize-none rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-100"
            />

            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              {/* Mode pills */}
              <div className="flex flex-wrap items-center gap-1.5">
                {MODE_OPTIONS.map((opt) => {
                  const Icon = opt.icon;
                  const active = mode === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setMode(opt.value)}
                      className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium transition ${
                        active
                          ? "bg-indigo-600 text-white shadow-xs"
                          : "bg-slate-100 text-slate-600 hover:bg-slate-200/80 hover:text-slate-900"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {opt.label}
                    </button>
                  );
                })}
              </div>

              {isRunning ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-rose-700"
                >
                  <Square className="h-3.5 w-3.5 fill-current" /> Stop
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleRun()}
                  disabled={!query.trim()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Send className="h-3.5 w-3.5" /> Run Research
                </button>
              )}
            </div>
          </div>

          {/* Error banner */}
          {streamError && (
            <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <p>{streamError}</p>
            </div>
          )}

          {/* Live multi-agent execution trace */}
          <AgentTrace steps={steps} retries={retries} isRunning={isRunning} />

          {/* Report Output */}
          {report && (
            <ReportViewer
              report={report}
              onSelectCitation={(cit) => setActiveCitation(cit)}
              onPapersChanged={loadBackendState}
            />
          )}

          {/* Empty state starter suggestions */}
          {!report && !isRunning && !streamError && (
            <div className="rounded-2xl border border-dashed border-slate-200 bg-white/60 p-6">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Try a research prompt
              </p>
              <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => setQuery(prompt)}
                    className="rounded-xl border border-slate-200 bg-white p-3.5 text-left text-xs leading-relaxed text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/30"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>

      {/* Slide-over Source Evidence Drawer */}
      <SourceDrawer
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
      />
    </div>
  );
}
