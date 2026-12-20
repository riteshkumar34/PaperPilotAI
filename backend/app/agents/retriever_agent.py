"""Literature Retriever Agent: Hybrid BM25 + Vector RRF over PDFs and live arXiv search."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.agents.state import ResearchState
from app.config import get_settings
from app.retriever import HybridRetriever, search_arxiv_papers

logger = logging.getLogger(__name__)


async def run_retriever_agent(
    state: ResearchState,
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    hybrid = retriever or HybridRetriever()
    paper_ids = state.get("paper_ids") or None
    mode = state.get("mode", "qa")
    retry_count = int(state.get("retry_count", 0))
    targeted_requery = (state.get("targeted_requery") or "").strip()

    if targeted_requery and retry_count > 0:
        queries = [targeted_requery]
    else:
        queries = list(state.get("sub_queries") or [state["query"]])

    per_query_k = max(5, settings.retrieval_top_k // max(len(queries), 1) + 3)

    # Seed with prior retrieved chunks on retry so we enrich rather than lose verified context
    merged_chunks: dict[str, dict[str, Any]] = {}
    if retry_count > 0:
        for existing in state.get("retrieved_chunks") or []:
            merged_chunks[existing["chunk_id"]] = existing

    total_bm25 = 0
    total_vec = 0
    tool_calls: list[dict[str, Any]] = []

    for q in queries:
        hits, stats = await hybrid.retrieve(
            q,
            top_k=per_query_k,
            paper_ids=paper_ids,
            use_dense=True,
        )
        total_bm25 += stats.get("bm25_hits", 0)
        total_vec += stats.get("vector_hits", 0)
        tool_calls.append(
            {
                "tool": "hybrid_retrieve",
                "input": q,
                "output_summary": (
                    f"{stats.get('returned', 0)} chunks "
                    f"(BM25: {stats.get('bm25_hits', 0)}, Vector: {stats.get('vector_hits', 0)})"
                ),
            }
        )
        for chunk in hits:
            data = chunk.model_dump()
            prev = merged_chunks.get(chunk.chunk_id)
            if prev is None or data["score"] > prev["score"]:
                merged_chunks[chunk.chunk_id] = data

    max_keep = min(settings.retrieval_top_k, 8) + (2 if mode in ("compare", "literature_review") else 0)
    if retry_count > 0:
        max_keep += 2
    final_chunks = sorted(merged_chunks.values(), key=lambda c: c["score"], reverse=True)[:max_keep]

    # Live arXiv search when requested, in discover mode, or when local library is empty
    arxiv_results = list(state.get("arxiv_results") or [])
    should_search_arxiv = bool(state.get("include_arxiv", False)) and (
        mode == "discover" or len(final_chunks) == 0 or (retry_count > 0 and len(final_chunks) < 3)
    )
    if should_search_arxiv:
        arxiv_query = targeted_requery if targeted_requery else queries[0]
        max_arxiv = int(state.get("max_arxiv_results", 4))
        try:
            found = await asyncio.to_thread(search_arxiv_papers, arxiv_query, max_arxiv)
            existing_ids = {a["arxiv_id"] for a in arxiv_results}
            for item in found:
                if item.arxiv_id not in existing_ids:
                    arxiv_results.append(item.model_dump())
                    existing_ids.add(item.arxiv_id)
            tool_calls.append(
                {
                    "tool": "arxiv_search",
                    "input": arxiv_query,
                    "output_summary": f"Found {len(found)} live arXiv papers",
                }
            )
        except Exception as exc:
            logger.warning("arXiv search failed for query '%s': %s", arxiv_query, exc)
            tool_calls.append(
                {
                    "tool": "arxiv_search",
                    "input": arxiv_query,
                    "output_summary": f"arXiv unavailable: {str(exc)[:80]}",
                }
            )

    return {
        "retrieved_chunks": final_chunks,
        "arxiv_results": arxiv_results,
        "retrieval_stats": {
            "queries_run": queries,
            "bm25_hits": total_bm25,
            "vector_hits": total_vec,
            "unique_chunks": len(final_chunks),
            "arxiv_count": len(arxiv_results),
            "tool_calls": tool_calls,
        },
        "targeted_requery": "",
    }
