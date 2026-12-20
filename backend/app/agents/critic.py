"""Critic / Fact-Checker Agent with deterministic citation verification + LLM groundedness check."""

from __future__ import annotations

import re
from typing import Any

from app.agents.state import ResearchState
from app.llm_factory import LLMClient, get_llm_client

_CITATION_RE = re.compile(r"\[(P\d+),\s*p\.?\s*(\d+)\]", re.IGNORECASE)

_SYSTEM_PROMPT = """You are the Critic / Fact-Checker Agent for PaperPilot AI.
Audit the DRAFT REPORT strictly against the RETRIEVED SOURCE CHUNKS.

Check:
1. Is every major factual claim, number, dataset, metric, and conclusion directly supported by the retrieved chunks?
2. Are any citations attached to a claim that actually belongs to a different paper or page?
3. If the report explicitly states there is insufficient evidence for an out-of-scope question without fabricating claims, groundedness should be high (90-100).

Respond strictly with valid JSON:
{
  "claim_groundedness_score": 0,
  "unsupported_claims": ["exact unsupported claim 1"],
  "needs_more_evidence": false,
  "targeted_requery": "focused retrieval query if needs_more_evidence is true, else empty string",
  "feedback": "concise actionable correction instructions"
}"""


def verify_citations_deterministic(
    draft_report: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically verify every `[P#, p.#]` marker against retrieved chunks."""
    valid_pairs = {
        (c["paper_label"].upper(), int(c["page_number"]))
        for c in retrieved_chunks
    }
    valid_labels = {c["paper_label"].upper() for c in retrieved_chunks}

    details: list[dict[str, Any]] = []
    valid_count = 0
    invalid_count = 0
    seen_markers: set[str] = set()

    for match in _CITATION_RE.finditer(draft_report):
        label = match.group(1).upper()
        page = int(match.group(2))
        marker = f"[{label}, p.{page}]"
        if marker in seen_markers:
            continue
        seen_markers.add(marker)

        if (label, page) in valid_pairs:
            valid_count += 1
            details.append(
                {
                    "marker": marker,
                    "paper_label": label,
                    "page_number": page,
                    "valid": True,
                    "reason": "Matched retrieved chunk.",
                }
            )
        else:
            invalid_count += 1
            if label not in valid_labels:
                reason = f"Paper label '{label}' was not in retrieved context."
            else:
                reason = f"Page {page} of '{label}' was not in retrieved chunks."
            details.append(
                {
                    "marker": marker,
                    "paper_label": label,
                    "page_number": page,
                    "valid": False,
                    "reason": reason,
                }
            )

    return {
        "valid_citations": valid_count,
        "invalid_citations": invalid_count,
        "total_citations": valid_count + invalid_count,
        "citation_details": details,
    }


async def run_critic_agent(
    state: ResearchState,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    draft = (state.get("draft_report") or "").strip()
    chunks = state.get("retrieved_chunks") or []
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", 2))

    # 1. Deterministic citation marker verification
    det = verify_citations_deterministic(draft, chunks)

    # 2. LLM claim-level groundedness verification (compact prompt snippets)
    llm = llm_client or get_llm_client()
    max_snippet_chars = 850
    chunks_block = (
        "\n\n".join(
            f"[{c['paper_label']}, p.{c['page_number']}] ({c['chunk_id']}): "
            f"{c['text'].strip()[:max_snippet_chars]}{'...' if len(c['text'].strip()) > max_snippet_chars else ''}"
            for c in chunks[:8]
        )
        if chunks
        else "(No retrieved PDF chunks.)"
    )
    user_prompt = (
        f"Original User Query: {state['query']}\n"
        f"Deterministic Citation Check: {det['valid_citations']} valid, "
        f"{det['invalid_citations']} invalid out of {det['total_citations']} unique citations.\n\n"
        f"=== RETRIEVED SOURCE CHUNKS ===\n{chunks_block}\n\n"
        f"=== DRAFT REPORT ===\n{draft}\n"
    )

    llm_eval = await llm.generate_json(
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=1200,
    )

    raw_score = int(max(0, min(100, round(float(llm_eval.get("claim_groundedness_score", 80))))))
    unsupported = [str(u).strip() for u in (llm_eval.get("unsupported_claims") or []) if str(u).strip()]
    needs_more = bool(llm_eval.get("needs_more_evidence", False))
    targeted_requery = str(llm_eval.get("targeted_requery") or "").strip()
    feedback = str(llm_eval.get("feedback") or "").strip()

    # Combine deterministic citation validity with claim groundedness score
    if det["invalid_citations"] > 0:
        citation_ratio = det["valid_citations"] / max(det["total_citations"], 1)
        combined_score = int(round(0.65 * raw_score + 0.35 * (citation_ratio * 100)))
    else:
        combined_score = raw_score

    # Decide conditional routing
    has_issues = (
        det["invalid_citations"] > 0
        or len(unsupported) > 0
        or combined_score < 78
    )

    route = "finish"
    next_retry_count = retry_count
    retry_history = list(state.get("retry_history") or [])
    new_feedback = ""

    if has_issues and retry_count < max_retries:
        next_retry_count = retry_count + 1
        if needs_more and targeted_requery and chunks:
            route = "retriever_agent"
        elif needs_more and targeted_requery:
            route = "retriever_agent"
        else:
            route = "synthesizer_agent"

        issue_lines: list[str] = []
        if det["invalid_citations"] > 0:
            bad = [d["marker"] + " (" + d["reason"] + ")" for d in det["citation_details"] if not d["valid"]]
            issue_lines.append("Invalid citations to fix or remove: " + "; ".join(bad))
        if unsupported:
            issue_lines.append("Unsupported claims to remove or substantiate: " + "; ".join(unsupported))
        if feedback:
            issue_lines.append("Reviewer notes: " + feedback)
        new_feedback = "\n".join(issue_lines)

        retry_history.append(
            {
                "attempt": next_retry_count,
                "target_node": route,
                "reason": feedback or f"{det['invalid_citations']} invalid citations, {len(unsupported)} unsupported claims",
                "groundedness_score": combined_score,
            }
        )

    critic_eval = {
        "groundedness_score": combined_score,
        "valid_citations": det["valid_citations"],
        "invalid_citations": det["invalid_citations"],
        "total_citations": det["total_citations"],
        "citation_details": det["citation_details"],
        "unsupported_claims": unsupported,
        "feedback": feedback or ("All checks passed." if route == "finish" else new_feedback),
        "route": route,
        "targeted_requery": targeted_requery,
    }

    return {
        "critic_eval": critic_eval,
        "retry_count": next_retry_count,
        "retry_history": retry_history,
        "critic_feedback": new_feedback,
        "targeted_requery": targeted_requery if route == "retriever_agent" else "",
    }
