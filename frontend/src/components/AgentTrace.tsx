"use client";

import {
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  FileSearch,
  Layers,
  Loader2,
  PenTool,
  RefreshCw,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import { useState } from "react";
import type { AgentNodeName, AgentStepState, RetryEvent } from "@/lib/types";

interface AgentTraceProps {
  steps: AgentStepState[];
  retries: RetryEvent[];
  isRunning: boolean;
}

const NODE_ICONS: Record<AgentNodeName, typeof BrainCircuit> = {
  planner_agent: BrainCircuit,
  retriever_agent: FileSearch,
  analyst_agent: Layers,
  synthesizer_agent: PenTool,
  critic_agent: ShieldCheck,
};

export function AgentTrace({ steps, retries, isRunning }: AgentTraceProps) {
  const [expandedNode, setExpandedNode] = useState<AgentNodeName | null>(null);

  const hasActivity = steps.some((s) => s.status !== "idle");
  if (!hasActivity && !isRunning) return null;

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Agent Execution Trace
          </span>
          {isRunning && (
            <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700">
              <Loader2 className="h-3 w-3 animate-spin" /> Running
            </span>
          )}
        </div>

        {retries.length > 0 && (
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
            <RefreshCw className="h-3 w-3" />
            Critic Retry Loop ×{retries.length}
          </span>
        )}
      </div>

      {/* Horizontal compact stepper */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
        {steps.map((step, index) => {
          const Icon = NODE_ICONS[step.node];
          const isExpanded = expandedNode === step.node;

          const cardTone =
            step.status === "running"
              ? "border-indigo-400 bg-indigo-50/60 ring-1 ring-indigo-200"
              : step.status === "done"
              ? "border-emerald-200 bg-emerald-50/40"
              : step.status === "retry"
              ? "border-amber-300 bg-amber-50/60"
              : step.status === "error"
              ? "border-rose-300 bg-rose-50/60"
              : "border-slate-200 bg-slate-50/60";

          return (
            <button
              key={step.node}
              type="button"
              onClick={() =>
                setExpandedNode((prev) => (prev === step.node ? null : step.node))
              }
              className={`flex flex-col items-start rounded-xl border p-2.5 text-left transition ${cardTone} hover:shadow-xs`}
            >
              <div className="flex w-full items-center justify-between">
                <div className="flex items-center gap-1.5">
                  {step.status === "running" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600" />
                  ) : step.status === "done" ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                  ) : step.status === "retry" ? (
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-600" />
                  ) : (
                    <Icon className="h-3.5 w-3.5 text-slate-400" />
                  )}
                  <span className="text-[10px] font-bold text-slate-400">
                    0{index + 1}
                  </span>
                </div>
                {step.latencyMs !== undefined && (
                  <span className="inline-flex items-center gap-0.5 font-mono text-[10px] font-medium text-slate-600">
                    <Clock className="h-2.5 w-2.5" />
                    {step.latencyMs >= 1000
                      ? `${(step.latencyMs / 1000).toFixed(2)}s`
                      : `${Math.round(step.latencyMs)}ms`}
                  </span>
                )}
              </div>

              <div className="mt-1.5 flex w-full items-center justify-between">
                <span className="text-xs font-semibold text-slate-800">
                  {step.label}
                </span>
                {step.output &&
                  (isExpanded ? (
                    <ChevronDown className="h-3 w-3 text-slate-400" />
                  ) : (
                    <ChevronRight className="h-3 w-3 text-slate-400" />
                  ))}
              </div>

              {step.attempt > 1 && (
                <span className="mt-1 rounded bg-amber-100 px-1.5 py-0.5 text-[9px] font-semibold text-amber-800">
                  attempt #{step.attempt}
                </span>
              )}

              {step.toolCalls.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {Array.from(new Set(step.toolCalls.map((t) => t.tool))).map(
                    (toolName) => (
                      <span
                        key={toolName}
                        className="inline-flex items-center gap-0.5 rounded bg-white px-1.5 py-0.5 font-mono text-[9px] font-medium text-slate-600 ring-1 ring-slate-200"
                      >
                        <Wrench className="h-2 w-2" />
                        {toolName}
                      </span>
                    )
                  )}
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* Retry callouts */}
      {retries.length > 0 && (
        <div className="mt-3 space-y-1.5">
          {retries.map((r, i) => (
            <div
              key={`${r.retry_count}-${i}`}
              className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-xs text-amber-900"
            >
              <RefreshCw className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
              <div>
                <span className="font-semibold">
                  Retry #{r.retry_count} →{" "}
                  <code className="font-mono text-[11px]">{r.target_node}</code>
                </span>{" "}
                <span className="text-amber-800">
                  (groundedness {r.groundedness_score}%): {r.reason}
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Expanded node details */}
      {expandedNode && (
        <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50 p-3">
          {(() => {
            const step = steps.find((s) => s.node === expandedNode);
            if (!step) return null;
            return (
              <div className="space-y-2 text-xs">
                <div className="flex items-center justify-between font-semibold text-slate-700">
                  <span>{step.label} Node Output</span>
                  <span className="font-mono text-[11px] text-slate-500">
                    {step.node}
                  </span>
                </div>
                {step.toolCalls.length > 0 && (
                  <div className="space-y-1">
                    {step.toolCalls.map((tc, idx) => (
                      <div
                        key={idx}
                        className="rounded-md bg-white px-2.5 py-1.5 text-[11px] ring-1 ring-slate-200"
                      >
                        <span className="font-mono font-semibold text-indigo-700">
                          {tc.tool}
                        </span>{" "}
                        <span className="text-slate-500">&ldquo;{tc.input}&rdquo;</span>{" "}
                        <span className="text-slate-700">→ {tc.output_summary}</span>
                      </div>
                    ))}
                  </div>
                )}
                {step.output && (
                  <pre className="max-h-56 overflow-auto rounded-lg bg-slate-900 p-2.5 font-mono text-[11px] leading-relaxed text-slate-100">
                    {JSON.stringify(step.output, null, 2)}
                  </pre>
                )}
              </div>
            );
          })()}
        </div>
      )}
    </section>
  );
}
