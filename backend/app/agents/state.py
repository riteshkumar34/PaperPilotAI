"""Typed LangGraph state definition for the PaperPilot AI workflow."""

from __future__ import annotations

from typing import Any, Callable, TypedDict


class ResearchState(TypedDict, total=False):
    # Input
    query: str
    requested_mode: str  # auto | qa | compare | literature_review | discover
    paper_ids: list[str]
    include_arxiv: bool
    max_arxiv_results: int
    max_retries: int

    # Planner output
    mode: str  # qa | compare | literature_review | discover
    sub_queries: list[str]
    planner_rationale: str

    # Retriever output
    retrieved_chunks: list[dict[str, Any]]
    arxiv_results: list[dict[str, Any]]
    retrieval_stats: dict[str, Any]
    targeted_requery: str

    # Analyst output
    paper_analyses: list[dict[str, Any]]

    # Synthesizer output
    draft_report: str
    source_citations: list[dict[str, Any]]

    # Critic & loop control
    critic_eval: dict[str, Any]
    retry_count: int
    retry_history: list[dict[str, Any]]
    critic_feedback: str

    # Observability
    trace_events: list[dict[str, Any]]
    total_start_ms: float
    error: str | None


EventCallback = Callable[[dict[str, Any]], Any]
