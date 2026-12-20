"use client";

import {
  BookOpen,
  Check,
  Download,
  ExternalLink,
  FileText,
  Globe,
  Loader2,
  Plus,
  Search,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { useRef, useState } from "react";
import {
  deletePaperById,
  fetchPaperBibtex,
  ingestArxivPaper,
  searchArxiv,
  uploadPaperPdf,
} from "@/lib/api";
import type { ArxivPaperResult, HealthStatus, PaperMetadata } from "@/lib/types";

interface SidebarLibraryProps {
  papers: PaperMetadata[];
  selectedPaperIds: string[];
  onToggleSelectPaper: (paperId: string) => void;
  onPapersChanged: () => Promise<void>;
  health: HealthStatus | null;
}

export function SidebarLibrary({
  papers,
  selectedPaperIds,
  onToggleSelectPaper,
  onPapersChanged,
  health,
}: SidebarLibraryProps) {
  const [activeTab, setActiveTab] = useState<"library" | "arxiv">("library");
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // arXiv search state
  const [arxivQuery, setArxivQuery] = useState("");
  const [arxivResults, setArxivResults] = useState<ArxivPaperResult[]>([]);
  const [searchingArxiv, setSearchingArxiv] = useState(false);
  const [arxivError, setArxivError] = useState<string | null>(null);
  const [ingestingId, setIngestingId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploadError(null);
    setUploading(true);
    try {
      for (const file of Array.from(files)) {
        if (!file.name.toLowerCase().endsWith(".pdf")) {
          setUploadError("Only PDF files can be indexed.");
          continue;
        }
        await uploadPaperPdf(file);
      }
      await onPapersChanged();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleDelete = async (paperId: string) => {
    setDeletingId(paperId);
    try {
      await deletePaperById(paperId);
      await onPapersChanged();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Failed to delete paper.");
    } finally {
      setDeletingId(null);
    }
  };

  const handleBibtexDownload = async (paper: PaperMetadata) => {
    try {
      const res = await fetchPaperBibtex(paper.paper_id);
      const blob = new Blob([res.bibtex], { type: "application/x-bibtex;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${paper.label.toLowerCase()}_${paper.paper_id}.bib`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "BibTeX export failed.");
    }
  };

  const handleArxivSearch = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = arxivQuery.trim();
    if (q.length < 2) return;
    setArxivError(null);
    setSearchingArxiv(true);
    try {
      const items = await searchArxiv(q, 6);
      setArxivResults(items);
    } catch (err) {
      setArxivError(err instanceof Error ? err.message : "arXiv search failed.");
    } finally {
      setSearchingArxiv(false);
    }
  };

  const handleIngestArxiv = async (paper: ArxivPaperResult) => {
    setArxivError(null);
    setIngestingId(paper.arxiv_id);
    try {
      await ingestArxivPaper(paper);
      setArxivResults((prev) =>
        prev.map((item) =>
          item.arxiv_id === paper.arxiv_id ? { ...item, already_indexed: true } : item
        )
      );
      await onPapersChanged();
    } catch (err) {
      setArxivError(err instanceof Error ? err.message : "Failed to ingest arXiv paper.");
    } finally {
      setIngestingId(null);
    }
  };

  return (
    <aside className="flex h-full w-full shrink-0 flex-col border-r border-slate-200 bg-white lg:w-80 xl:w-[340px]">
      {/* Brand header */}
      <div className="border-b border-slate-200 px-4 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-slate-900">
                PaperPilot AI
              </h1>
              <p className="text-[11px] font-medium text-slate-500">
                Multi-Agent Research Studio
              </p>
            </div>
          </div>
          {health && (
            <span
              title={`${health.provider} / ${health.model} (${health.vector_store_backend})`}
              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                health.api_key_configured
                  ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                  : "bg-amber-50 text-amber-700 ring-1 ring-amber-200"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health.api_key_configured ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              {health.provider}
            </span>
          )}
        </div>

        {/* Tab switcher */}
        <div className="mt-4 grid grid-cols-2 rounded-lg bg-slate-100 p-1 text-xs font-medium">
          <button
            onClick={() => setActiveTab("library")}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 transition ${
              activeTab === "library"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" />
            Library ({papers.length})
          </button>
          <button
            onClick={() => setActiveTab("arxiv")}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 transition ${
              activeTab === "arxiv"
                ? "bg-white text-slate-900 shadow-xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Globe className="h-3.5 w-3.5" />
            arXiv Search
          </button>
        </div>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto px-4 py-4">
        {activeTab === "library" ? (
          <div className="space-y-4">
            {/* Drag-and-drop uploader */}
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                void handleFiles(e.dataTransfer.files);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`cursor-pointer rounded-xl border-2 border-dashed p-4 text-center transition ${
                isDragging
                  ? "border-indigo-500 bg-indigo-50/70"
                  : "border-slate-200 bg-slate-50/80 hover:border-indigo-300 hover:bg-indigo-50/30"
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                multiple
                className="hidden"
                onChange={(e) => void handleFiles(e.target.files)}
              />
              {uploading ? (
                <div className="flex flex-col items-center gap-1.5 py-1">
                  <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
                  <p className="text-xs font-medium text-slate-700">
                    Parsing PDF & indexing chunks...
                  </p>
                </div>
              ) : (
                <div className="flex flex-col items-center gap-1 py-1">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-white text-indigo-600 shadow-xs ring-1 ring-slate-200">
                    <Upload className="h-4 w-4" />
                  </div>
                  <p className="mt-1 text-xs font-semibold text-slate-800">
                    Drop PDF papers here
                  </p>
                  <p className="text-[11px] text-slate-500">
                    or click to browse (PyMuPDF + Hybrid Index)
                  </p>
                </div>
              )}
            </div>

            {uploadError && (
              <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {uploadError}
              </p>
            )}

            {/* Paper list */}
            <div>
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  Indexed Papers
                </span>
                {selectedPaperIds.length > 0 && (
                  <span className="text-[11px] font-medium text-indigo-600">
                    {selectedPaperIds.length} scoped
                  </span>
                )}
              </div>

              {papers.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-200 px-4 py-6 text-center">
                  <FileText className="mx-auto h-6 w-6 text-slate-300" />
                  <p className="mt-2 text-xs font-medium text-slate-600">
                    No papers indexed yet
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    Upload a PDF or switch to arXiv Search to add papers.
                  </p>
                </div>
              ) : (
                <ul className="space-y-2.5">
                  {papers.map((paper) => {
                    const isSelected = selectedPaperIds.includes(paper.paper_id);
                    return (
                      <li
                        key={paper.paper_id}
                        className={`group rounded-xl border p-3 transition ${
                          isSelected
                            ? "border-indigo-300 bg-indigo-50/40"
                            : "border-slate-200 bg-white hover:border-slate-300"
                        }`}
                      >
                        <div className="flex items-start gap-2.5">
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => onToggleSelectPaper(paper.paper_id)}
                            title="Scope research queries to selected papers"
                            className="mt-1 h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          />
                          <div className="min-w-0 flex-1">
                            <div className="flex items-center gap-1.5">
                              <span className="inline-flex shrink-0 items-center rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-indigo-700 ring-1 ring-indigo-200">
                                {paper.label}
                              </span>
                              {paper.year && (
                                <span className="text-[10px] font-medium text-slate-400">
                                  {paper.year}
                                </span>
                              )}
                              <span
                                title={
                                  paper.has_embeddings
                                    ? "Hybrid BM25 + dense vector indexed"
                                    : "BM25 lexical index"
                                }
                                className={`ml-auto h-1.5 w-1.5 rounded-full ${
                                  paper.has_embeddings ? "bg-emerald-500" : "bg-slate-300"
                                }`}
                              />
                            </div>
                            <p className="mt-1 line-clamp-2 text-xs font-semibold leading-snug text-slate-800">
                              {paper.title}
                            </p>
                            <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
                              <span>
                                {paper.page_count}p · {paper.chunk_count} chunks
                              </span>
                              <div className="flex items-center gap-1">
                                <button
                                  onClick={() => void handleBibtexDownload(paper)}
                                  title="Download BibTeX"
                                  className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-indigo-600"
                                >
                                  <Download className="h-3.5 w-3.5" />
                                </button>
                                <button
                                  onClick={() => void handleDelete(paper.paper_id)}
                                  disabled={deletingId === paper.paper_id}
                                  title="Remove paper"
                                  className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-600 disabled:opacity-50"
                                >
                                  {deletingId === paper.paper_id ? (
                                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                                  ) : (
                                    <Trash2 className="h-3.5 w-3.5" />
                                  )}
                                </button>
                              </div>
                            </div>
                          </div>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <form onSubmit={(e) => void handleArxivSearch(e)} className="relative">
              <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={arxivQuery}
                onChange={(e) => setArxivQuery(e.target.value)}
                placeholder="e.g., retrieval augmented generation"
                className="w-full rounded-lg border border-slate-200 bg-slate-50 py-2 pl-9 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-indigo-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-100"
              />
              <button
                type="submit"
                disabled={searchingArxiv || arxivQuery.trim().length < 2}
                className="mt-2 flex w-full items-center justify-center gap-1.5 rounded-lg bg-slate-900 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800 disabled:opacity-50"
              >
                {searchingArxiv ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" /> Searching arXiv...
                  </>
                ) : (
                  <>
                    <Globe className="h-3.5 w-3.5" /> Search Live arXiv
                  </>
                )}
              </button>
            </form>

            {arxivError && (
              <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {arxivError}
              </p>
            )}

            <div className="space-y-2.5">
              {arxivResults.map((item) => (
                <div
                  key={item.arxiv_id}
                  className="rounded-xl border border-slate-200 bg-white p-3"
                >
                  <div className="flex items-center justify-between gap-2 text-[10px] font-medium text-slate-500">
                    <span className="font-mono text-indigo-600">arXiv:{item.arxiv_id}</span>
                    <span>{item.year ?? "n.d."}</span>
                  </div>
                  <p className="mt-1 text-xs font-semibold leading-snug text-slate-900">
                    {item.title}
                  </p>
                  <p className="mt-0.5 line-clamp-1 text-[11px] text-slate-500">
                    {item.authors.slice(0, 3).join(", ")}
                    {item.authors.length > 3 ? " et al." : ""}
                  </p>
                  <p className="mt-1.5 line-clamp-3 text-[11px] leading-relaxed text-slate-600">
                    {item.abstract}
                  </p>
                  <div className="mt-2.5 flex items-center gap-2">
                    <button
                      onClick={() => void handleIngestArxiv(item)}
                      disabled={item.already_indexed || ingestingId === item.arxiv_id}
                      className={`flex flex-1 items-center justify-center gap-1 rounded-md py-1.5 text-[11px] font-medium transition ${
                        item.already_indexed
                          ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200"
                          : "bg-indigo-600 text-white hover:bg-indigo-700 disabled:opacity-60"
                      }`}
                    >
                      {item.already_indexed ? (
                        <>
                          <Check className="h-3 w-3" /> In Library
                        </>
                      ) : ingestingId === item.arxiv_id ? (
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
                      href={item.pdf_url}
                      target="_blank"
                      rel="noreferrer"
                      title="Open PDF"
                      className="rounded-md border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-50 hover:text-slate-900"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Footer status */}
      <div className="border-t border-slate-100 bg-slate-50/70 px-4 py-2.5 text-[11px] text-slate-500">
        {health ? (
          <div className="flex items-center justify-between">
            <span>{health.indexed_chunks} chunks indexed</span>
            <span className="font-mono text-[10px]">
              {health.embeddings_enabled ? "BM25+Vec" : "BM25"}
            </span>
          </div>
        ) : (
          <span>Connecting to backend...</span>
        )}
      </div>
    </aside>
  );
}
