# PaperPilot AI

**A stateful Multi-Agent AI Research Paper Assistant built with LangGraph, Hybrid BM25 + Vector RRF Retrieval, live arXiv discovery, automated Critic fact-checking, and clickable page-level citations.**

![PaperPilot AI Demo](docs/screenshot-placeholder.png)
> `[Add screenshot/GIF here]`

---

## Key Features

- **Genuine Stateful Multi-Agent Orchestration (LangGraph `StateGraph`)** — Five specialized agents coordinate over a typed state graph with conditional feedback loops (not sequential hardcoded prompt chains).
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF)** — Combines `BM25Okapi` lexical scoring with dense cosine similarity over a persistent local JSON + NumPy vector store (Python 3.13 compatible, zero C++/`onnxruntime` build issues). Automatically falls back to BM25-only if the configured provider has no embedding endpoint.
- **Live arXiv Search & One-Click Ingestion** — Search live arXiv papers, inspect abstracts, download PDFs directly into your library, parse page-by-page with PyMuPDF (`fitz`), and export clean BibTeX.
- **Automated Critic / Fact-Checker Loop** — Deterministically verifies every `[P#, p.#]` citation marker against retrieved chunks and runs claim-level groundedness scoring. Routes back to `retriever_agent` (targeted re-query) or `synthesizer_agent` (claim revision) up to 2 retries when unsupported claims or invalid citations are detected.
- **Interactive Next.js Workspace with Live SSE Trace** — Real-time stepper showing every agent transition, tool badges, per-node latency in `ms`, amber retry loop callouts, styled comparison tables, and a slide-over source drawer revealing the exact verbatim chunk for every clickable citation badge.
- **Provider-Agnostic LLM Layer** — Switch cleanly between **Gemini**, **OpenAI**, and **Groq** via `.env`. Never hardcodes API keys or fabricates responses when `LLM_API_KEY` is missing.
- **Built-in Evaluation Harness** — Includes `backend/eval/test_cases.json` (10 QA, compare, literature review, and out-of-scope guardrail cases) and `backend/eval/run_eval.py`.

---

## Multi-Agent Architecture

```mermaid
flowchart TD
    START([User Research Query]) --> PLAN["Planner / Router Agent<br/>Classify mode & decompose into 2-4 sub-queries"]
    PLAN --> RET["Literature Retriever Agent<br/>Hybrid BM25 + Vector RRF & live arXiv search"]
    RET --> ANA["Paper Analyst Agent<br/>Extract structured JSON tied to chunk_ids"]
    ANA --> SYN["Synthesizer / Writer Agent<br/>Markdown report, tables & [P#, p.#] citations"]
    SYN --> CRIT["Critic / Fact-Checker Agent<br/>Verify citations & claim groundedness"]

    CRIT -- "Pass (grounded & valid citations)<br/>OR retry_count >= 2" --> DONE([Final Report + SSE Stream])
    CRIT -- "Needs more evidence<br/>(retry_count < 2)" --> RET
    CRIT -- "Unsupported claims / bad citations<br/>(retry_count < 2)" --> SYN
```

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Orchestration** | LangGraph (`StateGraph`), Pydantic v2, TypedDict state |
| **Backend API** | Python 3.13+, FastAPI, Uvicorn, Server-Sent Events (SSE), `httpx` |
| **Parsing & Retrieval** | PyMuPDF (`fitz`), `rank-bm25`, NumPy cosine similarity (persistent JSON + `.npz`), Reciprocal Rank Fusion, `arxiv` |
| **LLM Providers** | Gemini, OpenAI, Groq (env-configured REST clients) |
| **Frontend** | Next.js 15 (App Router), TypeScript, Tailwind CSS v4, `react-markdown`, `remark-gfm`, Lucide Icons |

---

## Project Structure

```text
├── .env.example                 # Environment template (copy to .env)
├── .gitignore
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── config.py            # Typed env settings
│   │   ├── schemas.py           # Pydantic v2 domain & API models
│   │   ├── llm_factory.py       # Gemini / OpenAI / Groq REST factory + embeddings
│   │   ├── storage.py           # Persistent JSON + NumPy cosine vector store
│   │   ├── ingestion.py         # PyMuPDF page-by-page parser & section-hint chunker
│   │   ├── retriever.py         # Hybrid BM25 + Vector RRF + live arXiv API
│   │   ├── bibtex.py            # BibTeX generator
│   │   ├── agents/
│   │   │   ├── state.py
│   │   │   ├── planner.py
│   │   │   ├── retriever_agent.py
│   │   │   ├── analyst.py
│   │   │   ├── synthesizer.py
│   │   │   └── critic.py
│   │   ├── graph.py             # Compiled LangGraph StateGraph + SSE streamer
│   │   └── main.py              # FastAPI routes
│   ├── eval/
│   │   ├── test_cases.json      # 10 QA, compare, lit-review & guardrail prompts
│   │   └── run_eval.py          # Computes Citation Validity, Groundedness, Retry Rate, Latency
│   └── tests/
│       └── test_smoke.py        # Smoke tests (no live API key required)
└── frontend/
    ├── package.json
    └── src/
        ├── app/                 # layout.tsx, globals.css, page.tsx
        ├── lib/                 # types.ts, api.ts (SSE stream parser)
        └── components/          # SidebarLibrary, AgentTrace, ReportViewer, SourceDrawer, ConfigBanner, ResearchWorkspace
```

---

## Quick Start

### 1. Configure Environment Variables

Copy `.env.example` to `.env` in the repository root and set your `LLM_API_KEY`:

```powershell
Copy-Item .env.example .env
```

Example `.env`:

```env
LLM_PROVIDER=gemini
LLM_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=text-embedding-004
LLM_API_KEY=your_api_key_here
```

> **Note:** Groq does not provide an embeddings endpoint. When `LLM_PROVIDER=groq`, retrieval automatically falls back to BM25-only mode.

### 2. Run the Backend (FastAPI + LangGraph)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 3. Run the Frontend (Next.js)

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health status, configured provider/model (never exposes key), vector store backend, paper/chunk counts |
| `GET` | `/api/papers` | List all indexed papers in the local library |
| `POST` | `/api/papers/upload` | Upload PDF, parse page-by-page with PyMuPDF, chunk, embed (if enabled), and index |
| `DELETE` | `/api/papers/{paper_id}` | Remove a paper, its chunks, and its stored vectors |
| `POST` | `/api/papers/arxiv-search` | Live arXiv search returning title, authors, year, abstract, `arxiv_id`, `pdf_url` |
| `POST` | `/api/papers/arxiv-ingest` | Download, parse, and index a selected arXiv paper into the local library |
| `GET` | `/api/papers/{paper_id}/bibtex` | Export accurate BibTeX for a single indexed paper |
| `POST` | `/api/research/export-bibtex` | Export a combined BibTeX bundle for selected or all indexed papers |
| `POST` | `/api/research/stream` | SSE endpoint streaming `step_start`, `tool_call`, `step_end`, `critic_decision`, `retry_triggered`, `final_report`, and `error` events |

---

## Smoke Tests & Evaluation Suite

### Backend Smoke Tests (no API key required)

```powershell
cd backend
.\.venv\Scripts\pytest.exe -v tests\test_smoke.py
```

Verifies LangGraph compilation, PyMuPDF page-by-page parsing, persistent JSON + NumPy cosine similarity search, BM25 + RRF fusion, deterministic citation checking, BibTeX export, and FastAPI `/api/health` + missing-key SSE error handling.

### Multi-Agent Evaluation Suite (requires `LLM_API_KEY`)

1. Upload or ingest 1–3 research PDFs into the library via the UI or API.
2. Run:

```powershell
cd backend
.\.venv\Scripts\python.exe -m eval.run_eval
```

Outputs a summary table and saves full per-case metrics to `backend/eval/eval_results.json`.

### Latest Evaluation Results

> `[Paste run_eval.py results]`

| Metric | Value |
| --- | --- |
| Cases Completed | — / 10 |
| Citation Validity % | — |
| Average Groundedness % | — |
| Critic Retry Rate % | — |
| Average Latency (ms) | — |

---

## License

MIT
