"""Planner / Router Agent: classifies research mode and decomposes queries."""

from __future__ import annotations

from typing import Any

from app.agents.state import ResearchState
from app.llm_factory import LLMClient, get_llm_client
from app.storage import get_store

_VALID_MODES = {"qa", "compare", "literature_review", "discover"}

_SYSTEM_PROMPT = """You are the Planner / Router Agent for PaperPilot AI, an academic research assistant.
Your job is to:
1. Classify the user's research request into one mode:
   - "qa": Direct factual or conceptual question answerable from specific passages.
   - "compare": Side-by-side comparison of 2 or more methods, architectures, or papers.
   - "literature_review": Broad thematic synthesis, trends, evolution, and research gaps.
   - "discover": Finding new/relevant papers on arXiv when the library lacks coverage.
2. Decompose the query into 2 to 4 concise, targeted sub-queries optimized for hybrid BM25 + dense vector retrieval and arXiv search.
3. Respect the user's requested_mode unless it is "auto".

Respond strictly with valid JSON matching this schema:
{
  "mode": "qa | compare | literature_review | discover",
  "sub_queries": ["query 1", "query 2"],
  "needs_arxiv": true,
  "rationale": "brief 1-sentence routing rationale"
}"""


async def run_planner_agent(
    state: ResearchState,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    llm = llm_client or get_llm_client()
    store = get_store()
    papers = store.list_papers()
    selected_ids = set(state.get("paper_ids") or [])
    active_papers = [p for p in papers if not selected_ids or p.paper_id in selected_ids]

    paper_summary = (
        "\n".join(f"- [{p.label}] {p.title} ({p.year or 'n.d.'}, {p.page_count}p)" for p in active_papers[:12])
        if active_papers
        else "(No papers currently indexed in local library.)"
    )

    requested_mode = state.get("requested_mode", "auto")
    user_prompt = (
        f"User Query: {state['query']}\n"
        f"Requested Mode: {requested_mode}\n"
        f"Include arXiv Enabled: {state.get('include_arxiv', True)}\n"
        f"Indexed Library ({len(active_papers)} papers):\n{paper_summary}\n"
    )

    result = await llm.generate_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=1000,
    )

    mode = str(result.get("mode", "qa")).strip().lower()
    if requested_mode in _VALID_MODES:
        mode = requested_mode
    elif mode not in _VALID_MODES:
        mode = "discover" if not active_papers else "qa"

    raw_subs = result.get("sub_queries") or []
    sub_queries = [str(q).strip() for q in raw_subs if str(q).strip()][:4]
    if not sub_queries:
        sub_queries = [state["query"]]

    # Always force arXiv lookup if no local papers exist and arXiv is allowed
    needs_arxiv = bool(result.get("needs_arxiv", False))
    if (not active_papers or mode == "discover") and state.get("include_arxiv", True):
        needs_arxiv = True

    rationale = str(result.get("rationale") or f"Routed to '{mode}' with {len(sub_queries)} sub-queries.")

    return {
        "mode": mode,
        "sub_queries": sub_queries,
        "planner_rationale": rationale,
        "include_arxiv": bool(state.get("include_arxiv", True) and needs_arxiv)
        if active_papers
        else bool(state.get("include_arxiv", True)),
    }
