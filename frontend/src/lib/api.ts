import type {
  ArxivPaperResult,
  BibtexResponse,
  HealthStatus,
  PaperMetadata,
  ResearchMode,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    if (typeof data?.message === "string") return data.message;
  } catch {
    // ignore JSON error
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE_URL}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchPapers(): Promise<PaperMetadata[]> {
  const res = await fetch(`${API_BASE_URL}/api/papers`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadPaperPdf(file: File): Promise<PaperMetadata> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/papers/upload`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deletePaperById(paperId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/papers/${encodeURIComponent(paperId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function searchArxiv(
  query: string,
  maxResults = 6
): Promise<ArxivPaperResult[]> {
  const res = await fetch(`${API_BASE_URL}/api/papers/arxiv-search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, max_results: maxResults }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function ingestArxivPaper(
  paper: ArxivPaperResult
): Promise<PaperMetadata> {
  const res = await fetch(`${API_BASE_URL}/api/papers/arxiv-ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      arxiv_id: paper.arxiv_id,
      title: paper.title,
      authors: paper.authors,
      year: paper.year,
      abstract: paper.abstract,
      pdf_url: paper.pdf_url,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchPaperBibtex(paperId: string): Promise<BibtexResponse> {
  const res = await fetch(
    `${API_BASE_URL}/api/papers/${encodeURIComponent(paperId)}/bibtex`,
    { cache: "no-store" }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function exportResearchBibtex(
  paperIds?: string[]
): Promise<BibtexResponse> {
  const res = await fetch(`${API_BASE_URL}/api/research/export-bibtex`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paper_ids: paperIds ?? null }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export interface SSEEventMessage {
  event: string;
  data: Record<string, unknown>;
}

export async function streamResearchQuery(
  payload: {
    query: string;
    mode: ResearchMode;
    paper_ids?: string[];
    include_arxiv?: boolean;
  },
  onEvent: (msg: SSEEventMessage) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/research/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    throw new Error(await parseError(res));
  }
  if (!res.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const flushBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const rawLine of trimmed.split("\n")) {
      const line = rawLine.trimEnd();
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const joined = dataLines.join("\n");
    try {
      const parsed = JSON.parse(joined) as Record<string, unknown>;
      onEvent({ event: eventName, data: parsed });
    } catch {
      onEvent({ event: eventName, data: { raw: joined } });
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const chunk = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      flushBlock(chunk);
      sepIndex = buffer.indexOf("\n\n");
    }
  }
  if (buffer.trim()) {
    flushBlock(buffer);
  }
}
