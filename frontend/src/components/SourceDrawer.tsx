"use client";

import { BookOpen, ExternalLink, Hash, Layers, X } from "lucide-react";
import type { SourceCitationRef } from "@/lib/types";

interface SourceDrawerProps {
  citation: SourceCitationRef | null;
  onClose: () => void;
}

export function SourceDrawer({ citation, onClose }: SourceDrawerProps) {
  if (!citation) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      {/* Subtle backdrop */}
      <div
        className="fixed inset-0 bg-slate-900/20 backdrop-blur-[1px] transition-opacity"
        onClick={onClose}
      />

      {/* Drawer panel */}
      <aside className="relative z-10 flex h-full w-full max-w-md flex-col border-l border-slate-200 bg-white shadow-2xl">
        <div className="flex items-start justify-between border-b border-slate-200 px-5 py-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center rounded-md bg-indigo-600 px-2 py-0.5 font-mono text-xs font-semibold text-white">
                {citation.marker}
              </span>
              <span className="text-xs font-medium text-slate-500">
                Source Evidence
              </span>
            </div>
            <h3 className="text-sm font-semibold leading-snug text-slate-900">
              {citation.paper_title}
            </h3>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            aria-label="Close source drawer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {/* Metadata pills */}
          <div className="grid grid-cols-2 gap-2.5">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                <BookOpen className="h-3 w-3" /> Page
              </div>
              <p className="mt-0.5 text-sm font-semibold text-slate-900">
                Page {citation.page_number}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
              <div className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                <Layers className="h-3 w-3" /> Section
              </div>
              <p className="mt-0.5 truncate text-sm font-semibold text-slate-900">
                {citation.section_hint || "General"}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 text-xs text-slate-500">
            <Hash className="h-3.5 w-3.5" />
            <span className="font-mono">{citation.chunk_id}</span>
          </div>

          {/* Exact chunk text */}
          <div>
            <p className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
              Verbatim Retrieved Excerpt
            </p>
            <div className="rounded-xl border border-indigo-100 bg-indigo-50/30 p-4 text-sm leading-relaxed text-slate-800 whitespace-pre-wrap">
              {citation.text}
            </div>
          </div>
        </div>

        {citation.pdf_url && (
          <div className="border-t border-slate-200 bg-slate-50 px-5 py-3">
            <a
              href={citation.pdf_url}
              target="_blank"
              rel="noreferrer"
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-slate-900 py-2 text-xs font-medium text-white transition hover:bg-slate-800"
            >
              Open on arXiv ({citation.arxiv_id ?? "PDF"})
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        )}
      </aside>
    </div>
  );
}
