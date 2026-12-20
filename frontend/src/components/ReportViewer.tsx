"use client";

import {
  Check,
  Clock,
  Copy,
  Download,
  ExternalLink,
  FileText,
  Globe,
  Loader2,
  Plus,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { exportResearchBibtex, ingestArxivPaper } from "@/lib/api";
import type {
  ArxivPaperResult,
  FinalReportPayload,
  SourceCitationRef,
} from "@/lib/types";

interface ReportViewerProps {
  report: FinalReportPayload;
  onSelectCitation: (citation: SourceCitationRef) => void;
  onPapersChanged: () => Promise<void>;
}

const CITATION_SPLIT_RE = /(\[P\d+,\s*p\.?\s*\d+\])/gi;

function normalizeMarker(raw: string): string {
  const m = raw.match(/^\[(P\d+),\s*p\.?\s*(\d+)\]$/i);
  if (!m) return raw;
  return `[${m[1].toUpperCase()}, p.${parseInt(m[2], 10)}]`;
}

export function ReportViewer({
  report,
  onSelectCitation,
  onPapersChanged,
}: ReportViewerProps) {
  const [copied, setCopied] = useState(false);
  const [exportingBib, setExportingBib] = useState(false);
  const [ingestingArxivId, setIngestingArxivId] = useState<string | null>(null);
  const [addedArxivIds, setAddedArxivIds] = useState<string[]>([]);

  const citationMap = useMemo(() => {
    const map = new Map<string, SourceCitationRef>();
    for (const src of report.source_citations || []) {
      map.set(normalizeMarker(src.marker), src);
    }
    return map;
  }, [report.source_citations]);

  const renderWithCitations = (children: React.ReactNode): React.ReactNode => {
    return React.Children.map(children, (child) => {
      if (typeof child !== "string") return child;
      const parts = child.split(CITATION_SPLIT_RE);
      return parts.map((part, idx) => {
        if (!/^\[P\d+,\s*p\.?\s*\d+\]$/i.test(part)) {
          return <React.Fragment key={idx}>{part}</React.Fragment>;
        }
        const normalized = normalizeMarker(part);
        const target = citationMap.get(normalized);
        if (!target) {
          return (
            <span
              key={idx}
              title="Citation not matched in retrieved context"
              className="mx-0.5 inline-flex items-center rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-amber-800"
            >
              {normalized}
            </span>
          );
        }
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onSelectCitation(target)}
            title={`Inspect ${target.paper_title} — page ${target.page_number}`}
            className="mx-0.5 inline-flex cursor-pointer items-center rounded-md bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-200 transition hover:bg-indigo-600 hover:text-white"
          >
            {normalized}
          </button>
        );
      });
    });
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(report.report_markdown);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadMd = () => {
    const blob = new Blob([report.report_markdown], {
      type: "text/markdown;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "paperpilot-report.md";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadBib = async () => {
    setExportingBib(true);
    try {
      const ids =
        report.papers_used_ids && report.papers_used_ids.length > 0
          ? report.papers_used_ids
          : undefined;
      const res = await exportResearchBibtex(ids);
      const blob = new Blob([res.bibtex || "% No indexed papers to export\n"], {
        type: "application/x-bibtex;charset=utf-8",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "paperpilot-references.bib";
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setExportingBib(false);
    }
  };

  const handleAddCandidate = async (paper: ArxivPaperResult) => {
    setIngestingArxivId(paper.arxiv_id);
    try {
      await ingestArxivPaper(paper);
      setAddedArxivIds((prev) => [...prev, paper.arxiv_id]);
      await onPapersChanged();
    } finally {
      setIngestingArxivId(null);
    }
  };

  const groundedness = report.critic_eval?.groundedness_score ?? 0;
  const groundedColor =
    groundedness >= 85
      ? "text-emerald-700"
      : groundedness >= 70
      ? "text-amber-700"
      : "text-rose-700";

  return (
    <section className="space-y-4">
      {/* Top metrics strip */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
            <FileText className="h-3.5 w-3.5" /> Papers Used
          </div>
          <p className="mt-1 text-lg font-bold text-slate-900">
            {report.papers_used_count}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
            <ShieldCheck className="h-3.5 w-3.5" /> Groundedness
          </div>
          <p className={`mt-1 text-lg font-bold ${groundedColor}`}>
            {groundedness}%
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
            <RefreshCw className="h-3.5 w-3.5" /> Critic Loops
          </div>
          <p className="mt-1 text-lg font-bold text-slate-900">
            {report.retry_count}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5">
          <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
            <Clock className="h-3.5 w-3.5" /> Total Time
          </div>
          <p className="mt-1 text-lg font-bold text-slate-900">
            {(report.total_latency_ms / 1000).toFixed(2)}s
          </p>
        </div>
      </div>

      {/* Main report card */}
      <article className="rounded-2xl border border-slate-200 bg-white shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3">
          <div className="flex items-center gap-2">
            <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-slate-700">
              {report.mode.replace("_", " ")}
            </span>
            <span className="text-xs text-slate-500">
              {report.critic_eval?.valid_citations ?? 0}/
              {report.critic_eval?.total_citations ?? 0} citations verified
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-600" /> Copied
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" /> Copy Markdown
                </>
              )}
            </button>
            <button
              onClick={handleDownloadMd}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" /> .md
            </button>
            <button
              onClick={() => void handleDownloadBib()}
              disabled={exportingBib}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
            >
              {exportingBib ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              .bib
            </button>
          </div>
        </div>

        <div className="report-prose overflow-x-auto px-6 py-5">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              p: ({ children }) => <p>{renderWithCitations(children)}</p>,
              li: ({ children }) => <li>{renderWithCitations(children)}</li>,
              td: ({ children }) => <td>{renderWithCitations(children)}</td>,
              blockquote: ({ children }) => (
                <blockquote>{renderWithCitations(children)}</blockquote>
              ),
            }}
          >
            {report.report_markdown}
          </ReactMarkdown>
        </div>
      </article>

      {/* Live arXiv Discovery Candidates */}
      {report.arxiv_results && report.arxiv_results.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <Globe className="h-4 w-4 text-indigo-600" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
              Live arXiv Discovery Candidates
            </h3>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {report.arxiv_results.map((paper) => {
              const isAdded =
                paper.already_indexed || addedArxivIds.includes(paper.arxiv_id);
              return (
                <div
                  key={paper.arxiv_id}
                  className="flex flex-col justify-between rounded-xl border border-slate-200 bg-slate-50/60 p-3.5"
                >
                  <div>
                    <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
                      <span className="font-mono text-indigo-600">
                        arXiv:{paper.arxiv_id}
                      </span>
                      <span>{paper.year ?? "n.d."}</span>
                    </div>
                    <h4 className="mt-1 text-xs font-semibold text-slate-900">
                      {paper.title}
                    </h4>
                    <p className="mt-1 line-clamp-2 text-[11px] text-slate-600">
                      {paper.abstract}
                    </p>
                  </div>
                  <div className="mt-3 flex items-center gap-2">
                    <button
                      onClick={() => void handleAddCandidate(paper)}
                      disabled={isAdded || ingestingArxivId === paper.arxiv_id}
                      className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                        isAdded
                          ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                          : "bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-60"
                      }`}
                    >
                      {isAdded ? (
                        <>
                          <Check className="h-3 w-3" /> Added to Library
                        </>
                      ) : ingestingArxivId === paper.arxiv_id ? (
                        <>
                          <Loader2 className="h-3 w-3 animate-spin" /> Indexing...
                        </>
                      ) : (
                        <>
                          <Plus className="h-3 w-3" /> Add to Library
                        </>
                      )}
                    </button>
                    <a
                      href={paper.pdf_url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-600 hover:text-slate-900"
                    >
                      PDF <ExternalLink className="h-3 w-3" />
                    </a>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
