"""Smoke tests for PaperPilot AI backend (no live API key required)."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agents.critic import verify_citations_deterministic
from app.bibtex import generate_bibtex_bundle
from app.graph import build_research_graph
from app.ingestion import parse_pdf_to_paper_and_chunks
from app.main import app
from app.retriever import HybridRetriever, reciprocal_rank_fusion
from app.storage import LocalPaperStore


def _create_sample_pdf(path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Efficient Retrieval-Augmented Reasoning\n\n"
        "Abstract\n"
        "We propose HybridRRF, combining BM25 lexical matching and dense cosine similarity "
        "using Reciprocal Rank Fusion to improve academic question answering groundedness.\n\n"
        "1. Introduction\n"
        "Large language models often hallucinate citations when summarizing long PDFs. "
        "Our method anchors every generated claim to exact page numbers and chunk IDs.",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "2. Experiments\n"
        "On the SciQA benchmark, HybridRRF achieved 91.4% citation validity compared to 74.2% "
        "for single-pass generation, with an average latency of 2.8 seconds.\n\n"
        "3. Limitations\n"
        "Scanned image-only PDFs require external OCR preprocessing before ingestion.",
        fontsize=11,
    )
    doc.set_metadata({"title": "Efficient Retrieval-Augmented Reasoning", "author": "Ada Lovelace, Alan Turing"})
    doc.save(str(path))
    doc.close()


def test_graph_compiles():
    compiled = build_research_graph()
    graph_nodes = set(compiled.get_graph().nodes.keys())
    expected = {
        "planner_agent",
        "retriever_agent",
        "analyst_agent",
        "synthesizer_agent",
        "critic_agent",
    }
    assert expected.issubset(graph_nodes), f"Missing nodes: {expected - graph_nodes}"


def test_pdf_ingestion_store_and_hybrid_rrf():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pdf_path = tmp / "sample_paper.pdf"
        _create_sample_pdf(pdf_path)

        paper, chunks = parse_pdf_to_paper_and_chunks(
            pdf_path,
            paper_label="P1",
            original_filename="sample_paper.pdf",
        )
        assert paper.page_count == 2
        assert len(chunks) >= 2
        assert chunks[0].page_number == 1
        assert chunks[1].page_number == 2
        assert "Ada Lovelace" in paper.authors

        store = LocalPaperStore(store_dir=tmp / "store")
        # Provide deterministic unit vectors to verify cosine similarity + RRF fusion
        fake_vecs = [[1.0 if i == idx % 4 else 0.0 for i in range(4)] for idx in range(len(chunks))]
        saved = store.add_paper(paper, chunks, embeddings=fake_vecs)
        assert saved.has_embeddings is True

        vec_hits = store.vector_search([0.0, 1.0, 0.0, 0.0], top_k=2)
        assert len(vec_hits) >= 1
        assert vec_hits[0][0] == chunks[1].chunk_id

        retriever = HybridRetriever(store=store)
        hits, stats = asyncio.run(
            retriever.retrieve("SciQA citation validity HybridRRF", top_k=2, use_dense=False)
        )
        assert len(hits) >= 1
        assert stats["bm25_hits"] >= 1
        assert any("91.4%" in h.text for h in hits)

        # RRF sanity check
        fused = reciprocal_rank_fusion([("bm25", ["c2", "c1"]), ("vector", ["c2", "c3"])])
        assert fused[0][0] == "c2"
        assert set(fused[0][2]) == {"bm25", "vector"}

        # Deterministic citation checker
        det = verify_citations_deterministic(
            "HybridRRF reached 91.4% validity [P1, p.2]. Unverified claim [P9, p.7].",
            [h.model_dump() for h in hits],
        )
        assert det["valid_citations"] == 1
        assert det["invalid_citations"] == 1

        # BibTeX generation
        bib, entries = generate_bibtex_bundle([saved])
        assert "@misc{" in bib or "@article{" in bib
        assert "Efficient Retrieval-Augmented Reasoning" in bib
        assert len(entries) == 1


def test_api_health_and_missing_key_sse():
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "api_key" not in str(body).lower() or body["api_key_configured"] in (True, False)
    assert "vector_store_backend" in body

    resp_papers = client.get("/api/papers")
    assert resp_papers.status_code == 200
    assert isinstance(resp_papers.json(), list)

    # Confirm missing key streams clear error event rather than faking AI text
    if not body["api_key_configured"]:
        with client.stream(
            "POST",
            "/api/research/stream",
            json={"query": "Test query", "mode": "qa", "include_arxiv": False},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            raw = "".join(stream_resp.iter_text())
            assert "event: error" in raw
            assert "MISSING_API_KEY" in raw
