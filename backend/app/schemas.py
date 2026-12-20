"""Pydantic v2 domain and API schemas for PaperPilot AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

ResearchMode = Literal["auto", "qa", "compare", "literature_review", "discover"]
ConcreteMode = Literal["qa", "compare", "literature_review", "discover"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChunkRecord(BaseModel):
    chunk_id: str
    paper_id: str
    paper_label: str  # e.g., "P1"
    page_number: int
    section_hint: str = "General"
    text: str
    char_start: int = 0
    char_end: int = 0


class PaperMetadata(BaseModel):
    paper_id: str
    label: str  # e.g., "P1", "P2"
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    arxiv_id: str | None = None
    pdf_url: str | None = None
    venue: str | None = None
    source: Literal["upload", "arxiv"] = "upload"
    filename: str | None = None
    page_count: int = 0
    chunk_count: int = 0
    has_embeddings: bool = False
    added_at: str = Field(default_factory=utc_now_iso)


class RetrievedChunk(BaseModel):
    chunk_id: str
    paper_id: str
    paper_label: str
    paper_title: str
    page_number: int
    section_hint: str
    text: str
    score: float
    retrieval_sources: list[str] = Field(default_factory=list)  # ["bm25", "vector"]
    arxiv_id: str | None = None
    pdf_url: str | None = None


class ArxivPaperResult(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    year: int | None
    abstract: str
    pdf_url: str
    categories: list[str] = Field(default_factory=list)
    already_indexed: bool = False


class ArxivSearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    max_results: int = Field(default=6, ge=1, le=20)


class ArxivIngestRequest(BaseModel):
    arxiv_id: str = Field(min_length=4, max_length=64)
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    abstract: str | None = None
    pdf_url: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    provider: str
    model: str
    embedding_model: str
    api_key_configured: bool
    embeddings_enabled: bool
    vector_store_backend: str
    indexed_papers: int
    indexed_chunks: int


class PaperAnalysis(BaseModel):
    paper_id: str
    paper_label: str
    title: str
    problem_statement: str = ""
    methodology: str = ""
    datasets: list[str] = Field(default_factory=list)
    metrics_and_results: list[str] = Field(default_factory=list)
    key_limitations: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[str] = Field(default_factory=list)


class CitationCheckItem(BaseModel):
    marker: str
    paper_label: str
    page_number: int
    valid: bool
    reason: str = ""


class CriticEvaluation(BaseModel):
    groundedness_score: int = Field(ge=0, le=100)
    valid_citations: int = 0
    invalid_citations: int = 0
    total_citations: int = 0
    citation_details: list[CitationCheckItem] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    feedback: str = ""
    route: Literal["finish", "retriever_agent", "synthesizer_agent"] = "finish"
    targeted_requery: str = ""


class SourceCitationRef(BaseModel):
    marker: str  # e.g., "[P1, p.3]"
    chunk_id: str
    paper_id: str
    paper_label: str
    paper_title: str
    page_number: int
    section_hint: str
    text: str
    arxiv_id: str | None = None
    pdf_url: str | None = None


class ResearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    mode: ResearchMode = "auto"
    paper_ids: list[str] | None = None
    include_arxiv: bool = True
    max_arxiv_results: int = Field(default=4, ge=1, le=10)


class BibtexExportRequest(BaseModel):
    paper_ids: list[str] | None = None
    arxiv_ids: list[str] | None = None


class BibtexResponse(BaseModel):
    bibtex: str
    entry_count: int
    entries: list[dict[str, Any]] = Field(default_factory=list)
