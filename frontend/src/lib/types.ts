export type ResearchMode = "auto" | "qa" | "compare" | "literature_review" | "discover";

export interface HealthStatus {
  status: "ok";
  provider: string;
  model: string;
  embedding_model: string;
  api_key_configured: boolean;
  embeddings_enabled: boolean;
  vector_store_backend: string;
  indexed_papers: number;
  indexed_chunks: number;
}

export interface PaperMetadata {
  paper_id: string;
  label: string;
  title: string;
  authors: string[];
  year: number | null;
  abstract: string;
  arxiv_id: string | null;
  pdf_url: string | null;
  venue: string | null;
  source: "upload" | "arxiv";
  filename: string | null;
  page_count: number;
  chunk_count: number;
  has_embeddings: boolean;
  added_at: string;
}

export interface ArxivPaperResult {
  arxiv_id: string;
  title: string;
  authors: string[];
  year: number | null;
  abstract: string;
  pdf_url: string;
  categories: string[];
  already_indexed: boolean;
}

export interface SourceCitationRef {
  marker: string;
  chunk_id: string;
  paper_id: string;
  paper_label: string;
  paper_title: string;
  page_number: number;
  section_hint: string;
  text: string;
  arxiv_id: string | null;
  pdf_url: string | null;
}

export interface CitationCheckItem {
  marker: string;
  paper_label: string;
  page_number: number;
  valid: boolean;
  reason: string;
}

export interface CriticEvaluation {
  groundedness_score: number;
  valid_citations: number;
  invalid_citations: number;
  total_citations: number;
  citation_details: CitationCheckItem[];
  unsupported_claims: string[];
  feedback: string;
  route: "finish" | "retriever_agent" | "synthesizer_agent";
  targeted_requery?: string;
}

export interface PaperAnalysis {
  paper_id: string;
  paper_label: string;
  title: string;
  problem_statement: string;
  methodology: string;
  datasets: string[];
  metrics_and_results: string[];
  key_limitations: string[];
  supporting_chunk_ids: string[];
}

export interface RetryEvent {
  retry_count: number;
  target_node: string;
  reason: string;
  groundedness_score: number;
  targeted_requery?: string;
}

export interface ToolCallTrace {
  node: string;
  tool: string;
  input: string;
  output_summary: string;
}

export type AgentNodeName =
  | "planner_agent"
  | "retriever_agent"
  | "analyst_agent"
  | "synthesizer_agent"
  | "critic_agent";

export type StepStatus = "idle" | "running" | "done" | "retry" | "error";

export interface AgentStepState {
  node: AgentNodeName;
  label: string;
  status: StepStatus;
  attempt: number;
  latencyMs?: number;
  output?: Record<string, unknown>;
  toolCalls: ToolCallTrace[];
}

export interface FinalReportPayload {
  query: string;
  mode: string;
  report_markdown: string;
  source_citations: SourceCitationRef[];
  paper_analyses: PaperAnalysis[];
  arxiv_results: ArxivPaperResult[];
  papers_used_ids: string[];
  papers_used_count: number;
  critic_eval: CriticEvaluation;
  retry_count: number;
  retry_history: Array<{
    attempt: number;
    target_node: string;
    reason: string;
    groundedness_score: number;
  }>;
  total_latency_ms: number;
  provider: string;
  model: string;
}

export interface BibtexResponse {
  bibtex: string;
  entry_count: number;
  entries: Array<{
    paper_id: string;
    label: string;
    cite_key: string;
    title: string;
  }>;
}
