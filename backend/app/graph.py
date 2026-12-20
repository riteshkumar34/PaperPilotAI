"""LangGraph StateGraph orchestration and async SSE event streaming for PaperPilot AI."""

from __future__ import annotations

import logging
import time
from typing import Any, AsyncIterator

from langgraph.graph import END, START, StateGraph

from app.agents.analyst import run_analyst_agent
from app.agents.critic import run_critic_agent
from app.agents.planner import run_planner_agent
from app.agents.retriever_agent import run_retriever_agent
from app.agents.state import ResearchState
from app.agents.synthesizer import run_synthesizer_agent
from app.config import get_settings
from app.llm_factory import LLMProviderError, MissingAPIKeyError, get_llm_client

logger = logging.getLogger(__name__)


def _route_after_critic(state: ResearchState) -> str:
    """Conditional edge router driven by Critic / Fact-Checker output."""
    critic_eval = state.get("critic_eval") or {}
    route = critic_eval.get("route", "finish")
    if route == "retriever_agent":
        return "retriever_agent"
    if route == "synthesizer_agent":
        return "synthesizer_agent"
    return END


def build_research_graph():
    """Compile and return the stateful PaperPilot AI LangGraph workflow."""
    workflow = StateGraph(ResearchState)

    async def planner_node(state: ResearchState) -> dict[str, Any]:
        return await run_planner_agent(state)

    async def retriever_node(state: ResearchState) -> dict[str, Any]:
        return await run_retriever_agent(state)

    async def analyst_node(state: ResearchState) -> dict[str, Any]:
        return await run_analyst_agent(state)

    async def synthesizer_node(state: ResearchState) -> dict[str, Any]:
        return await run_synthesizer_agent(state)

    async def critic_node(state: ResearchState) -> dict[str, Any]:
        return await run_critic_agent(state)

    workflow.add_node("planner_agent", planner_node)
    workflow.add_node("retriever_agent", retriever_node)
    workflow.add_node("analyst_agent", analyst_node)
    workflow.add_node("synthesizer_agent", synthesizer_node)
    workflow.add_node("critic_agent", critic_node)

    workflow.add_edge(START, "planner_agent")
    workflow.add_edge("planner_agent", "retriever_agent")
    workflow.add_edge("retriever_agent", "analyst_agent")
    workflow.add_edge("analyst_agent", "synthesizer_agent")
    workflow.add_edge("synthesizer_agent", "critic_agent")

    workflow.add_conditional_edges(
        "critic_agent",
        _route_after_critic,
        {
            "retriever_agent": "retriever_agent",
            "synthesizer_agent": "synthesizer_agent",
            END: END,
        },
    )

    return workflow.compile()


def _summarize_node_output(node_name: str, state: ResearchState) -> dict[str, Any]:
    if node_name == "planner_agent":
        return {
            "mode": state.get("mode"),
            "sub_queries": state.get("sub_queries", []),
            "rationale": state.get("planner_rationale", ""),
            "include_arxiv": state.get("include_arxiv", False),
        }
    if node_name == "retriever_agent":
        stats = state.get("retrieval_stats") or {}
        return {
            "chunks_retrieved": len(state.get("retrieved_chunks") or []),
            "arxiv_papers": len(state.get("arxiv_results") or []),
            "bm25_hits": stats.get("bm25_hits", 0),
            "vector_hits": stats.get("vector_hits", 0),
            "queries_run": stats.get("queries_run", []),
        }
    if node_name == "analyst_agent":
        analyses = state.get("paper_analyses") or []
        return {
            "papers_analyzed": len(analyses),
            "labels": [a.get("paper_label") for a in analyses],
        }
    if node_name == "synthesizer_agent":
        report = state.get("draft_report") or ""
        return {
            "report_chars": len(report),
            "citations_linked": len(state.get("source_citations") or []),
        }
    if node_name == "critic_agent":
        return dict(state.get("critic_eval") or {})
    return {}


async def stream_research_workflow(
    *,
    query: str,
    mode: str = "auto",
    paper_ids: list[str] | None = None,
    include_arxiv: bool = True,
    max_arxiv_results: int = 4,
) -> AsyncIterator[dict[str, Any]]:
    """Run the compiled LangGraph workflow and yield structured live SSE events."""
    settings = get_settings()
    llm = get_llm_client()

    # Fail fast with a clear, actionable error if LLM_API_KEY is missing.
    try:
        llm.require_api_key()
    except MissingAPIKeyError as exc:
        yield {
            "event": "error",
            "data": {
                "code": "MISSING_API_KEY",
                "message": str(exc),
                "provider": settings.llm_provider,
            },
        }
        return

    graph = build_research_graph()
    workflow_start = time.perf_counter()

    initial_state: ResearchState = {
        "query": query,
        "requested_mode": mode,
        "paper_ids": list(paper_ids or []),
        "include_arxiv": include_arxiv,
        "max_arxiv_results": max_arxiv_results,
        "max_retries": settings.max_critic_retries,
        "retry_count": 0,
        "retry_history": [],
        "retrieved_chunks": [],
        "arxiv_results": [],
        "paper_analyses": [],
        "source_citations": [],
        "trace_events": [],
        "critic_feedback": "",
        "targeted_requery": "",
    }

    current_state: dict[str, Any] = dict(initial_state)
    node_start_ts = time.perf_counter()
    active_node: str | None = None

    # Emit start for the entry node before entering astream
    active_node = "planner_agent"
    yield {
        "event": "step_start",
        "data": {
            "node": active_node,
            "attempt": 1,
            "timestamp_ms": round((time.perf_counter() - workflow_start) * 1000, 1),
        },
    }

    try:
        async for update in graph.astream(initial_state, stream_mode="updates"):
            for node_name, delta in update.items():
                now = time.perf_counter()
                latency_ms = round((now - node_start_ts) * 1000, 1)
                current_state.update(delta)
                summary = _summarize_node_output(node_name, current_state)

                # Emit tool_call events recorded by retriever_agent
                if node_name == "retriever_agent":
                    for tc in (delta.get("retrieval_stats") or {}).get("tool_calls", []):
                        yield {
                            "event": "tool_call",
                            "data": {
                                "node": node_name,
                                "tool": tc["tool"],
                                "input": tc["input"],
                                "output_summary": tc["output_summary"],
                            },
                        }

                yield {
                    "event": "step_end",
                    "data": {
                        "node": node_name,
                        "latency_ms": latency_ms,
                        "attempt": int(current_state.get("retry_count", 0)) + 1
                        if node_name != "critic_agent"
                        else max(1, int(current_state.get("retry_count", 0))),
                        "output": summary,
                    },
                }

                # Determine next node for live UI stepper
                next_node: str | None = None
                if node_name == "planner_agent":
                    next_node = "retriever_agent"
                elif node_name == "retriever_agent":
                    next_node = "analyst_agent"
                elif node_name == "analyst_agent":
                    next_node = "synthesizer_agent"
                elif node_name == "synthesizer_agent":
                    next_node = "critic_agent"
                elif node_name == "critic_agent":
                    critic_eval = current_state.get("critic_eval") or {}
                    route = critic_eval.get("route", "finish")
                    yield {
                        "event": "critic_decision",
                        "data": critic_eval,
                    }
                    if route in ("retriever_agent", "synthesizer_agent"):
                        next_node = route
                        yield {
                            "event": "retry_triggered",
                            "data": {
                                "retry_count": int(current_state.get("retry_count", 1)),
                                "target_node": route,
                                "reason": critic_eval.get("feedback", "Critic requested revision."),
                                "groundedness_score": critic_eval.get("groundedness_score", 0),
                                "targeted_requery": critic_eval.get("targeted_requery", ""),
                            },
                        }

                node_start_ts = time.perf_counter()
                if next_node:
                    yield {
                        "event": "step_start",
                        "data": {
                            "node": next_node,
                            "attempt": int(current_state.get("retry_count", 0)) + 1,
                            "timestamp_ms": round((node_start_ts - workflow_start) * 1000, 1),
                        },
                    }

        total_latency_ms = round((time.perf_counter() - workflow_start) * 1000, 1)
        papers_used = sorted(
            {
                c["paper_id"]
                for c in (current_state.get("retrieved_chunks") or [])
            }
        )
        critic_eval = current_state.get("critic_eval") or {}

        yield {
            "event": "final_report",
            "data": {
                "query": query,
                "mode": current_state.get("mode", "qa"),
                "report_markdown": current_state.get("draft_report", ""),
                "source_citations": current_state.get("source_citations", []),
                "paper_analyses": current_state.get("paper_analyses", []),
                "arxiv_results": current_state.get("arxiv_results", []),
                "papers_used_ids": papers_used,
                "papers_used_count": len(papers_used),
                "critic_eval": critic_eval,
                "retry_count": int(current_state.get("retry_count", 0)),
                "retry_history": current_state.get("retry_history", []),
                "total_latency_ms": total_latency_ms,
                "provider": settings.llm_provider,
                "model": settings.llm_model,
            },
        }
    except MissingAPIKeyError as exc:
        yield {
            "event": "error",
            "data": {"code": "MISSING_API_KEY", "message": str(exc)},
        }
    except LLMProviderError as exc:
        yield {
            "event": "error",
            "data": {"code": "LLM_PROVIDER_ERROR", "message": str(exc)},
        }
    except Exception as exc:
        logger.exception("Research workflow failed")
        yield {
            "event": "error",
            "data": {"code": "WORKFLOW_ERROR", "message": str(exc)},
        }


async def run_research_once(
    *,
    query: str,
    mode: str = "auto",
    paper_ids: list[str] | None = None,
    include_arxiv: bool = True,
    max_arxiv_results: int = 4,
) -> dict[str, Any]:
    """Convenience helper that consumes the workflow stream and returns final_report."""
    final: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = []
    async for event in stream_research_workflow(
        query=query,
        mode=mode,
        paper_ids=paper_ids,
        include_arxiv=include_arxiv,
        max_arxiv_results=max_arxiv_results,
    ):
        trace.append(event)
        if event["event"] == "error":
            raise RuntimeError(event["data"].get("message", "Workflow error"))
        if event["event"] == "final_report":
            final = event["data"]
    if final is None:
        raise RuntimeError("Workflow completed without producing a final_report.")
    final["trace"] = trace
    return final
