"""Evaluation harness for PaperPilot AI.

Runs backend/eval/test_cases.json through the compiled LangGraph multi-agent
pipeline and reports:
  - Citation Validity %
  - Average Groundedness %
  - Critic Retry Rate %
  - Average Latency (ms)

Saves detailed output to backend/eval/eval_results.json.

Usage:
    cd backend
    python -m eval.run_eval
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.graph import run_research_once
from app.storage import get_store

TEST_CASES_PATH = Path(__file__).resolve().parent / "test_cases.json"
RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"


async def main() -> int:
    settings = get_settings()
    if not settings.has_api_key:
        print(
            f"[ERROR] LLM_API_KEY is not configured for provider '{settings.llm_provider}'.\n"
            "Copy .env.example to .env, add your API key, index 1-3 PDFs, and re-run."
        )
        return 1

    store = get_store()
    papers = store.list_papers()
    print(f"PaperPilot AI Evaluation | Provider: {settings.llm_provider} ({settings.llm_model})")
    print(f"Indexed library: {len(papers)} paper(s)\n")

    test_cases = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
    results: list[dict] = []

    for idx, case in enumerate(test_cases, start=1):
        print(f"[{idx}/{len(test_cases)}] {case['id']} ({case['category']}): {case['query'][:68]}...")
        try:
            report = await run_research_once(
                query=case["query"],
                mode=case.get("mode", "auto"),
                include_arxiv=bool(case.get("include_arxiv", False)),
            )
            critic = report.get("critic_eval") or {}
            valid = int(critic.get("valid_citations", 0))
            total = int(critic.get("total_citations", 0))
            cit_validity = (valid / total * 100.0) if total > 0 else 100.0
            groundedness = float(critic.get("groundedness_score", 0))
            retries = int(report.get("retry_count", 0))
            latency_ms = float(report.get("total_latency_ms", 0.0))

            row = {
                "id": case["id"],
                "category": case["category"],
                "status": "ok",
                "groundedness_score": groundedness,
                "valid_citations": valid,
                "invalid_citations": int(critic.get("invalid_citations", 0)),
                "total_citations": total,
                "citation_validity_pct": round(cit_validity, 1),
                "retry_count": retries,
                "latency_ms": round(latency_ms, 1),
                "papers_used": report.get("papers_used_count", 0),
                "unsupported_claims_count": len(critic.get("unsupported_claims") or []),
                "report_preview": (report.get("report_markdown") or "")[:300],
            }
            print(
                f"    -> Grounded: {groundedness:.0f}% | Citations: {valid}/{total} "
                f"({cit_validity:.0f}%) | Retries: {retries} | {latency_ms:.0f} ms"
            )
            results.append(row)
        except Exception as exc:
            print(f"    -> ERROR: {exc}")
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "status": "error",
                    "error": str(exc),
                }
            )

    ok_rows = [r for r in results if r["status"] == "ok"]
    if not ok_rows:
        print("\nNo evaluation cases succeeded.")
        return 1

    total_valid_cit = sum(r["valid_citations"] for r in ok_rows)
    total_all_cit = sum(r["total_citations"] for r in ok_rows)
    citation_validity_overall = (
        (total_valid_cit / total_all_cit * 100.0) if total_all_cit > 0 else 100.0
    )
    avg_groundedness = sum(r["groundedness_score"] for r in ok_rows) / len(ok_rows)
    retry_rate = (sum(1 for r in ok_rows if r["retry_count"] > 0) / len(ok_rows)) * 100.0
    avg_latency = sum(r["latency_ms"] for r in ok_rows) / len(ok_rows)

    summary = {
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "indexed_papers": len(papers),
        "cases_total": len(test_cases),
        "cases_passed": len(ok_rows),
        "citation_validity_pct": round(citation_validity_overall, 2),
        "avg_groundedness_pct": round(avg_groundedness, 2),
        "critic_retry_rate_pct": round(retry_rate, 2),
        "avg_latency_ms": round(avg_latency, 1),
    }

    payload = {"summary": summary, "results": results}
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("PAPERPILOT AI EVALUATION SUMMARY")
    print("=" * 68)
    print(f"{'Metric':<34} | {'Value':>18}")
    print("-" * 68)
    print(f"{'Cases Completed':<34} | {len(ok_rows):>12} / {len(test_cases)}")
    print(f"{'Citation Validity %':<34} | {citation_validity_overall:>17.1f}%")
    print(f"{'Average Groundedness %':<34} | {avg_groundedness:>17.1f}%")
    print(f"{'Critic Retry Rate %':<34} | {retry_rate:>17.1f}%")
    print(f"{'Average Latency (ms)':<34} | {avg_latency:>15.1f} ms")
    print("=" * 68)
    print(f"Saved detailed results to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
