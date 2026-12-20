"""Hybrid Retrieval (BM25 + Dense Vector RRF) and live arXiv search/download."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import arxiv
import httpx
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.ingestion import parse_pdf_to_paper_and_chunks
from app.llm_factory import LLMClient, get_llm_client
from app.schemas import ArxivPaperResult, ChunkRecord, PaperMetadata, RetrievedChunk
from app.storage import LocalPaperStore, get_store

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[str]]],
    rrf_k: int = 60,
) -> list[tuple[str, float, list[str]]]:
    """Fuse multiple ranked chunk_id lists using Reciprocal Rank Fusion (RRF).

    Returns list of (chunk_id, fused_score, source_names) sorted descending.
    """
    scores: dict[str, float] = {}
    sources: dict[str, list[str]] = {}
    for source_name, chunk_ids in ranked_lists:
        for rank, cid in enumerate(chunk_ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            src_list = sources.setdefault(cid, [])
            if source_name not in src_list:
                src_list.append(source_name)

    fused = [
        (cid, score, sources[cid])
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda item: item[1], reverse=True)
    return fused


class HybridRetriever:
    """Combines BM25Okapi lexical search and NumPy cosine vector similarity via RRF."""

    def __init__(
        self,
        store: LocalPaperStore | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.store = store or get_store()
        self.llm = llm_client or get_llm_client()

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        paper_ids: list[str] | None = None,
        use_dense: bool = True,
    ) -> tuple[list[RetrievedChunk], dict[str, int]]:
        settings = get_settings()
        limit = top_k or settings.retrieval_top_k
        filter_ids = set(paper_ids) if paper_ids else None
        chunks = self.store.get_chunks(filter_ids)
        if not chunks:
            return [], {"bm25_hits": 0, "vector_hits": 0}

        chunk_map: dict[str, ChunkRecord] = {c.chunk_id: c for c in chunks}
        papers_map: dict[str, PaperMetadata] = {p.paper_id: p for p in self.store.list_papers()}

        # 1. BM25 lexical retrieval
        corpus_tokens = [tokenize(c.text) for c in chunks]
        bm25 = BM25Okapi(corpus_tokens)
        q_tokens = tokenize(query)
        bm25_ranked_ids: list[str] = []
        if q_tokens:
            bm25_scores = bm25.get_scores(q_tokens)
            indexed = sorted(
                ((i, float(s)) for i, s in enumerate(bm25_scores) if s > 0.0),
                key=lambda x: x[1],
                reverse=True,
            )
            bm25_ranked_ids = [chunks[i].chunk_id for i, _ in indexed[: limit * 3]]
            if not bm25_ranked_ids:
                # Keep top fallback if query shares rare punctuation/terms
                fallback = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)
                bm25_ranked_ids = [chunks[i].chunk_id for i, _ in fallback[:limit]]

        # 2. Dense vector retrieval (if enabled & embeddings exist)
        vector_ranked_ids: list[str] = []
        if use_dense and self.llm.settings.embeddings_enabled:
            q_embs = await self.llm.embed_texts([query])
            if q_embs and len(q_embs) == 1:
                vec_hits = self.store.vector_search(
                    q_embs[0],
                    top_k=limit * 3,
                    paper_ids=filter_ids,
                )
                vector_ranked_ids = [cid for cid, _ in vec_hits if cid in chunk_map]

        ranked_lists: list[tuple[str, list[str]]] = [("bm25", bm25_ranked_ids)]
        if vector_ranked_ids:
            ranked_lists.append(("vector", vector_ranked_ids))

        fused = reciprocal_rank_fusion(ranked_lists, rrf_k=60)[:limit]
        results: list[RetrievedChunk] = []
        for cid, score, srcs in fused:
            chunk = chunk_map.get(cid)
            if not chunk:
                continue
            paper = papers_map.get(chunk.paper_id)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    paper_label=chunk.paper_label,
                    paper_title=paper.title if paper else chunk.paper_label,
                    page_number=chunk.page_number,
                    section_hint=chunk.section_hint,
                    text=chunk.text,
                    score=round(score, 5),
                    retrieval_sources=srcs,
                    arxiv_id=paper.arxiv_id if paper else None,
                    pdf_url=paper.pdf_url if paper else None,
                )
            )

        stats = {
            "bm25_hits": len(bm25_ranked_ids),
            "vector_hits": len(vector_ranked_ids),
            "returned": len(results),
        }
        return results, stats


def search_arxiv_papers(query: str, max_results: int = 6) -> list[ArxivPaperResult]:
    """Query the live arXiv API and return structured metadata."""
    store = get_store()
    client = arxiv.Client(page_size=max_results, delay_seconds=1.0, num_retries=2)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    results: list[ArxivPaperResult] = []
    for entry in client.results(search):
        raw_id = entry.get_short_id()
        existing = store.find_by_arxiv_id(raw_id)
        results.append(
            ArxivPaperResult(
                arxiv_id=raw_id,
                title=" ".join(entry.title.split()),
                authors=[a.name for a in entry.authors],
                year=entry.published.year if entry.published else None,
                abstract=" ".join(entry.summary.split()),
                pdf_url=entry.pdf_url or f"https://arxiv.org/pdf/{raw_id}.pdf",
                categories=list(entry.categories or []),
                already_indexed=existing is not None,
            )
        )
    return results


def fetch_arxiv_metadata(arxiv_id: str) -> ArxivPaperResult:
    """Fetch metadata for a single arXiv paper ID."""
    clean_id = arxiv_id.strip().replace("arXiv:", "")
    client = arxiv.Client(page_size=1, delay_seconds=0.5, num_retries=2)
    search = arxiv.Search(id_list=[clean_id])
    entries = list(client.results(search))
    if not entries:
        raise ValueError(f"arXiv paper '{clean_id}' not found.")
    entry = entries[0]
    short_id = entry.get_short_id()
    return ArxivPaperResult(
        arxiv_id=short_id,
        title=" ".join(entry.title.split()),
        authors=[a.name for a in entry.authors],
        year=entry.published.year if entry.published else None,
        abstract=" ".join(entry.summary.split()),
        pdf_url=entry.pdf_url or f"https://arxiv.org/pdf/{short_id}.pdf",
        categories=list(entry.categories or []),
    )


async def download_and_ingest_arxiv_paper(
    arxiv_id: str,
    *,
    title: str | None = None,
    authors: list[str] | None = None,
    year: int | None = None,
    abstract: str | None = None,
    pdf_url: str | None = None,
) -> PaperMetadata:
    """Download an arXiv PDF, parse with PyMuPDF, embed, and store locally."""
    settings = get_settings()
    store = get_store()
    llm = get_llm_client()

    clean_id = arxiv_id.strip().replace("arXiv:", "")
    existing = store.find_by_arxiv_id(clean_id)
    if existing:
        return existing

    if not title or not pdf_url:
        try:
            meta = fetch_arxiv_metadata(clean_id)
            title = title or meta.title
            authors = authors or meta.authors
            year = year or meta.year
            abstract = abstract or meta.abstract
            pdf_url = pdf_url or meta.pdf_url
        except Exception as exc:
            logger.warning("Could not fetch full metadata for arXiv %s: %s", clean_id, exc)
            pdf_url = pdf_url or f"https://arxiv.org/pdf/{clean_id}.pdf"

    target_pdf: Path = settings.uploads_dir / f"arxiv_{clean_id.replace('/', '_')}.pdf"
    async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
        resp = await client.get(pdf_url, headers={"User-Agent": "PaperPilot-AI/1.0"})
        resp.raise_for_status()
        target_pdf.write_bytes(resp.content)

    label = store.allocate_next_label()
    paper, chunks = parse_pdf_to_paper_and_chunks(
        target_pdf,
        paper_label=label,
        original_filename=target_pdf.name,
        source="arxiv",
        title_override=title,
        authors_override=authors,
        year_override=year,
        abstract_override=abstract,
        arxiv_id=clean_id,
        pdf_url=pdf_url,
        chunk_size=settings.chunk_size_chars,
        chunk_overlap=settings.chunk_overlap_chars,
    )

    embeddings = None
    if llm.settings.embeddings_enabled and chunks:
        embeddings = await llm.embed_texts([c.text for c in chunks])

    return store.add_paper(paper, chunks, embeddings=embeddings)
