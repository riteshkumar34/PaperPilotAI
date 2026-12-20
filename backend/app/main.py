"""FastAPI entrypoint for PaperPilot AI."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from app.bibtex import generate_bibtex_bundle, generate_bibtex_entry
from app.config import get_settings
from app.graph import stream_research_workflow
from app.ingestion import parse_pdf_to_paper_and_chunks
from app.llm_factory import get_llm_client
from app.retriever import download_and_ingest_arxiv_paper, search_arxiv_papers
from app.schemas import (
    ArxivIngestRequest,
    ArxivPaperResult,
    ArxivSearchRequest,
    BibtexExportRequest,
    BibtexResponse,
    HealthResponse,
    PaperMetadata,
    ResearchRequest,
)
from app.storage import LocalPaperStore, get_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

settings = get_settings()

app = FastAPI(
    title="PaperPilot AI API",
    description="Multi-Agent AI Research Paper Assistant powered by LangGraph + Hybrid RRF Retrieval",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_filename(name: str) -> str:
    stem = Path(name).stem
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "paper"
    return f"{clean[:80]}.pdf"


def _format_sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    cfg = get_settings()
    stats = get_store().get_stats()
    return HealthResponse(
        status="ok",
        provider=cfg.llm_provider,
        model=cfg.llm_model,
        embedding_model=cfg.effective_embedding_model or "bm25-only",
        api_key_configured=cfg.has_api_key,
        embeddings_enabled=cfg.embeddings_enabled,
        vector_store_backend=LocalPaperStore.BACKEND_NAME,
        indexed_papers=stats["paper_count"],
        indexed_chunks=stats["chunk_count"],
    )


@app.get("/api/papers", response_model=list[PaperMetadata])
async def list_papers() -> list[PaperMetadata]:
    return get_store().list_papers()


@app.post("/api/papers/upload", response_model=PaperMetadata)
async def upload_paper(file: UploadFile = File(...)) -> PaperMetadata:
    filename = file.filename or "uploaded_paper.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if not content[:5].startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Uploaded file does not appear to be a valid PDF.")

    cfg = get_settings()
    store = get_store()
    llm = get_llm_client()

    target_path = cfg.uploads_dir / _safe_filename(filename)
    # Avoid colliding with different files having the same name
    counter = 1
    while target_path.exists():
        stem = Path(_safe_filename(filename)).stem
        target_path = cfg.uploads_dir / f"{stem}_{counter}.pdf"
        counter += 1
    target_path.write_bytes(content)

    try:
        label = store.allocate_next_label()
        paper, chunks = parse_pdf_to_paper_and_chunks(
            target_path,
            paper_label=label,
            original_filename=filename,
            source="upload",
            chunk_size=cfg.chunk_size_chars,
            chunk_overlap=cfg.chunk_overlap_chars,
        )
    except Exception as exc:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Failed to parse PDF: {exc}") from exc

    if not chunks:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in PDF (scanned image-only PDFs require OCR).",
        )

    embeddings = None
    if llm.settings.embeddings_enabled:
        embeddings = await llm.embed_texts([c.text for c in chunks])

    saved = store.add_paper(paper, chunks, embeddings=embeddings)
    logger.info(
        "Indexed uploaded PDF %s as %s (%d pages, %d chunks, embeddings=%s)",
        filename,
        saved.label,
        saved.page_count,
        saved.chunk_count,
        saved.has_embeddings,
    )
    return saved


@app.delete("/api/papers/{paper_id}")
async def delete_paper(paper_id: str) -> dict[str, object]:
    store = get_store()
    paper = store.get_paper(paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
    deleted = store.delete_paper(paper_id)
    return {"deleted": deleted, "paper_id": paper_id, "label": paper.label}


@app.post("/api/papers/arxiv-search", response_model=list[ArxivPaperResult])
async def arxiv_search(req: ArxivSearchRequest) -> list[ArxivPaperResult]:
    try:
        results = await asyncio.to_thread(search_arxiv_papers, req.query, req.max_results)
        return results
    except Exception as exc:
        logger.exception("arXiv search failed")
        raise HTTPException(status_code=502, detail=f"arXiv search failed: {exc}") from exc


@app.post("/api/papers/arxiv-ingest", response_model=PaperMetadata)
async def arxiv_ingest(req: ArxivIngestRequest) -> PaperMetadata:
    try:
        paper = await download_and_ingest_arxiv_paper(
            arxiv_id=req.arxiv_id,
            title=req.title,
            authors=req.authors,
            year=req.year,
            abstract=req.abstract,
            pdf_url=req.pdf_url,
        )
        return paper
    except Exception as exc:
        logger.exception("arXiv ingest failed for %s", req.arxiv_id)
        raise HTTPException(status_code=502, detail=f"Failed to ingest arXiv paper: {exc}") from exc


@app.get("/api/papers/{paper_id}/bibtex", response_model=BibtexResponse)
async def get_paper_bibtex(paper_id: str) -> BibtexResponse:
    paper = get_store().get_paper(paper_id)
    if not paper:
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
    cite_key, block = generate_bibtex_entry(paper)
    return BibtexResponse(
        bibtex=block,
        entry_count=1,
        entries=[
            {
                "paper_id": paper.paper_id,
                "label": paper.label,
                "cite_key": cite_key,
                "title": paper.title,
            }
        ],
    )


@app.post("/api/research/export-bibtex", response_model=BibtexResponse)
async def export_bibtex(req: BibtexExportRequest) -> BibtexResponse:
    store = get_store()
    all_papers = store.list_papers()

    selected: list[PaperMetadata] = []
    if req.paper_ids:
        id_set = set(req.paper_ids)
        selected = [p for p in all_papers if p.paper_id in id_set]
    elif req.arxiv_ids:
        arx_set = {a.split("v")[0] for a in req.arxiv_ids}
        selected = [
            p for p in all_papers if p.arxiv_id and p.arxiv_id.split("v")[0] in arx_set
        ]
    else:
        selected = all_papers

    if not selected:
        return BibtexResponse(bibtex="", entry_count=0, entries=[])

    bundle, entries = generate_bibtex_bundle(selected)
    return BibtexResponse(bibtex=bundle, entry_count=len(entries), entries=entries)


@app.post("/api/research/stream")
async def research_stream(req: ResearchRequest) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        async for evt in stream_research_workflow(
            query=req.query,
            mode=req.mode,
            paper_ids=req.paper_ids,
            include_arxiv=req.include_arxiv,
            max_arxiv_results=req.max_arxiv_results,
        ):
            yield _format_sse(evt["event"], evt["data"])

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
