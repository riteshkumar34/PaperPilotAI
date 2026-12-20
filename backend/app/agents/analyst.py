"""Paper Analyst Agent: extracts structured per-paper JSON grounded in chunk IDs."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from app.agents.state import ResearchState
from app.llm_factory import LLMClient, get_llm_client

_SYSTEM_PROMPT = """You are the Paper Analyst Agent for PaperPilot AI.
Extract structured academic findings ONLY from the provided retrieved excerpts.
Rules:
1. Never invent datasets, numbers, metrics, or claims not explicitly present in the excerpts.
2. If a field is not supported by the excerpts, leave it empty ("") or [].
3. Tie every analyzed paper to exact `supporting_chunk_ids` taken verbatim from the input.

Respond strictly with valid JSON:
{
  "analyses": [
    {
      "paper_id": "string",
      "paper_label": "P1",
      "title": "string",
      "problem_statement": "concise statement",
      "methodology": "core approach / architecture",
      "datasets": ["dataset 1"],
      "metrics_and_results": ["metric = value (mention exact chunk_id or page)"],
      "key_limitations": ["limitation 1"],
      "supporting_chunk_ids": ["P1_p2_c3"]
    }
  ]
}"""


async def run_analyst_agent(
    state: ResearchState,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    chunks = state.get("retrieved_chunks") or []
    if not chunks:
        return {"paper_analyses": []}

    llm = llm_client or get_llm_client()

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk["paper_id"]].append(chunk)

    context_blocks: list[str] = []
    valid_chunk_ids: set[str] = set()
    max_chunks_total = 8
    max_chunks_per_paper = max(2, max_chunks_total // max(len(grouped), 1))
    max_snippet_chars = 900
    used_chunks = 0

    for paper_id, p_chunks in grouped.items():
        if used_chunks >= max_chunks_total:
            break
        first = p_chunks[0]
        header = f"=== Paper [{first['paper_label']}] (paper_id={paper_id}) | Title: {first['paper_title']} ==="
        lines = [header]
        for c in p_chunks[:max_chunks_per_paper]:
            if used_chunks >= max_chunks_total:
                break
            valid_chunk_ids.add(c["chunk_id"])
            snippet = c["text"].strip()
            if len(snippet) > max_snippet_chars:
                snippet = snippet[:max_snippet_chars].rstrip() + "..."
            lines.append(
                f"[{c['chunk_id']} | page {c['page_number']} | section: {c['section_hint']}]\n{snippet}"
            )
            used_chunks += 1
        context_blocks.append("\n\n".join(lines))

    user_prompt = (
        f"Research Query: {state['query']}\n"
        f"Mode: {state.get('mode', 'qa')}\n\n"
        "Analyze ONLY the excerpts below (keep fields concise):\n\n"
        + "\n\n---\n\n".join(context_blocks)
    )

    result = await llm.generate_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.1,
        max_tokens=1800,
    )

    raw_analyses = result.get("analyses") or []
    cleaned: list[dict[str, Any]] = []
    for item in raw_analyses:
        if not isinstance(item, dict):
            continue
        cited_ids = [
            str(cid) for cid in (item.get("supporting_chunk_ids") or []) if str(cid) in valid_chunk_ids
        ]
        cleaned.append(
            {
                "paper_id": str(item.get("paper_id", "")),
                "paper_label": str(item.get("paper_label", "")),
                "title": str(item.get("title", "")),
                "problem_statement": str(item.get("problem_statement", "")),
                "methodology": str(item.get("methodology", "")),
                "datasets": [str(x) for x in (item.get("datasets") or [])],
                "metrics_and_results": [str(x) for x in (item.get("metrics_and_results") or [])],
                "key_limitations": [str(x) for x in (item.get("key_limitations") or [])],
                "supporting_chunk_ids": cited_ids,
            }
        )

    return {"paper_analyses": cleaned}
