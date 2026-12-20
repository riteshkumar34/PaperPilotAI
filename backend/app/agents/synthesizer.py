"""Synthesizer / Writer Agent: produces Markdown research reports with strict inline citations."""

from __future__ import annotations

import json
import re
from typing import Any

from app.agents.state import ResearchState
from app.llm_factory import LLMClient, get_llm_client

_CITATION_RE = re.compile(r"\[(P\d+),\s*p\.?\s*(\d+)\]", re.IGNORECASE)

_SYSTEM_PROMPT = """You are the Synthesizer / Writer Agent for PaperPilot AI.
Write a crisp, publication-quality academic synthesis in Markdown grounded STRICTLY in the provided retrieved chunks and structured paper analyses.

CRITICAL CITATION RULES:
1. Every factual claim, number, dataset, method, or limitation drawn from an indexed paper MUST include an inline citation badge in the exact format: `[P1, p.3]` (where P1 is the paper_label and 3 is the EXACT page_number of the supporting chunk).
2. NEVER fabricate a paper label or page number that does not appear in the provided excerpts.
3. If the indexed excerpts do NOT contain enough evidence to answer the query (or the query is out of scope), state clearly: "Insufficient evidence in the indexed papers to answer this question." Do NOT hallucinate answers from outside knowledge.
4. When 2 or more distinct papers are present, include a clean Markdown side-by-side comparison table comparing Problem, Methodology, Datasets, Key Results, and Limitations (with citations).
5. Include a brief "Research Gaps & Open Questions" section when mode is "compare" or "literature_review".
6. If live arXiv results are provided and indexed chunks are sparse or mode is "discover", list the relevant arXiv papers with their arXiv IDs, years, and concise takeaways clearly marked as unindexed discovery candidates (do NOT use `[P#, p.#]` markers for unindexed arXiv abstracts).
7. Do NOT output a References section with invented entries; keep the report tight and scannable."""


def _build_source_citations(
    report_md: str,
    retrieved_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Map every cited `[P#, p.#]` marker in the report to its best matching retrieved chunk."""
    by_label_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for chunk in retrieved_chunks:
        key = (chunk["paper_label"].upper(), int(chunk["page_number"]))
        by_label_page.setdefault(key, []).append(chunk)

    seen: set[str] = set()
    sources: list[dict[str, Any]] = []
    for match in _CITATION_RE.finditer(report_md):
        label = match.group(1).upper()
        page = int(match.group(2))
        marker = f"[{label}, p.{page}]"
        if marker in seen:
            continue
        seen.add(marker)
        candidates = by_label_page.get((label, page))
        if not candidates:
            continue
        best = max(candidates, key=lambda c: c.get("score", 0.0))
        sources.append(
            {
                "marker": marker,
                "chunk_id": best["chunk_id"],
                "paper_id": best["paper_id"],
                "paper_label": label,
                "paper_title": best["paper_title"],
                "page_number": page,
                "section_hint": best.get("section_hint", "General"),
                "text": best["text"],
                "arxiv_id": best.get("arxiv_id"),
                "pdf_url": best.get("pdf_url"),
            }
        )
    return sources


async def run_synthesizer_agent(
    state: ResearchState,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    llm = llm_client or get_llm_client()
    chunks = state.get("retrieved_chunks") or []
    analyses = state.get("paper_analyses") or []
    arxiv_results = state.get("arxiv_results") or []
    mode = state.get("mode", "qa")
    critic_feedback = (state.get("critic_feedback") or "").strip()

    prompt_chunks = chunks[:8]
    max_snippet_chars = 950

    distinct_papers = sorted({c["paper_label"] for c in prompt_chunks})
    available_markers = sorted(
        {f"[{c['paper_label']}, p.{c['page_number']}]" for c in prompt_chunks}
    )

    def _clip(text: str, limit: int = max_snippet_chars) -> str:
        t = text.strip()
        return t if len(t) <= limit else t[:limit].rstrip() + "..."

    chunks_block = (
        "\n\n".join(
            f"--- [{c['paper_label']}, p.{c['page_number']}] | chunk_id={c['chunk_id']} | "
            f"title={c['paper_title']} | section={c['section_hint']} ---\n{_clip(c['text'])}"
            for c in prompt_chunks
        )
        if prompt_chunks
        else "(No indexed PDF chunks available.)"
    )

    analyses_block = (
        json.dumps(analyses, separators=(",", ":"), ensure_ascii=False)
        if analyses
        else "[]"
    )

    arxiv_block = (
        "\n".join(
            f"- arXiv:{a['arxiv_id']} ({a.get('year') or 'n.d.'}) **{a['title']}** "
            f"by {', '.join((a.get('authors') or [])[:3])}. Abstract: {(a.get('abstract') or '')[:220]}..."
            for a in arxiv_results[:4]
        )
        if arxiv_results
        else "(No live arXiv discovery candidates fetched.)"
    )

    retry_note = ""
    if critic_feedback:
        retry_note = (
            "\n\nIMPORTANT — CRITIC CORRECTION REQUEST (Previous draft failed verification):\n"
            f"{critic_feedback}\n"
            "Remove or rewrite every unsupported claim and fix/remove any invalid citation markers."
        )

    user_prompt = (
        f"Research Query: {state['query']}\n"
        f"Mode: {mode}\n"
        f"Distinct Indexed Papers Present ({len(distinct_papers)}): {', '.join(distinct_papers) or 'None'}\n"
        f"Valid Citation Markers You May Use: {', '.join(available_markers) or 'None'}\n"
        f"{retry_note}\n\n"
        f"=== Structured Paper Analyses ===\n{analyses_block}\n\n"
        f"=== Retrieved Source Chunks ===\n{chunks_block}\n\n"
        f"=== Live arXiv Discovery Candidates (unindexed) ===\n{arxiv_block}\n\n"
        "Write the final Markdown report now."
    )

    report_md = await llm.generate_text(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.2,
        max_tokens=2200,
    )

    sources = _build_source_citations(report_md, chunks)
    return {
        "draft_report": report_md.strip(),
        "source_citations": sources,
    }
