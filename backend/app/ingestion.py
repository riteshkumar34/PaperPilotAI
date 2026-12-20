"""PDF ingestion using PyMuPDF (fitz) with page-level tracking and section hints."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from app.schemas import ChunkRecord, PaperMetadata

_SECTION_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(abstract|introduction|background|related work|preliminaries|method|methodology|"
    r"approach|architecture|model|framework|system|experiments|experimental setup|"
    r"evaluation|results|discussion|analysis|ablation|limitations|conclusion|"
    r"conclusions|future work|references|appendix)\b",
    re.IGNORECASE,
)


def _clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated line breaks typical of two-column academic PDFs
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize runs of spaces/tabs per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _detect_section_hint(text: str, current_section: str) -> str:
    for line in text.split("\n"):
        candidate = line.strip()
        if not candidate or len(candidate) > 85:
            continue
        match = _SECTION_PATTERN.match(candidate)
        if match:
            return candidate.title() if candidate.isupper() else candidate
    return current_section


def _extract_year(text: str) -> int | None:
    years = re.findall(r"\b(19[9]\d|20[0-3]\d)\b", text[:4000])
    if years:
        nums = [int(y) for y in years if 1990 <= int(y) <= 2030]
        if nums:
            return max(nums)
    return None


def _extract_title_from_pdf(doc: fitz.Document, fallback_name: str) -> str:
    meta_title = (doc.metadata or {}).get("title") or ""
    meta_title = meta_title.strip()
    if meta_title and len(meta_title) >= 6 and "untitled" not in meta_title.lower():
        return meta_title

    if len(doc) > 0:
        blocks = doc[0].get_text("dict").get("blocks", [])
        largest_size = 0.0
        best_text = ""
        for block in blocks:
            if block.get("type") != 0:
                continue
            lines_text: list[str] = []
            max_span_size = 0.0
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    t = span.get("text", "").strip()
                    sz = float(span.get("size", 0.0))
                    if t:
                        lines_text.append(t)
                        if sz > max_span_size:
                            max_span_size = sz
            joined = " ".join(lines_text).strip()
            if (
                max_span_size > largest_size
                and 8 <= len(joined) <= 220
                and not joined.lower().startswith("arxiv:")
            ):
                largest_size = max_span_size
                best_text = joined
        if best_text:
            return best_text

    return Path(fallback_name).stem.replace("_", " ").replace("-", " ").title()


def _extract_authors_from_pdf(doc: fitz.Document) -> list[str]:
    raw_author = ((doc.metadata or {}).get("author") or "").strip()
    if not raw_author:
        return []
    parts = re.split(r",|;|\band\b", raw_author)
    return [p.strip() for p in parts if 2 <= len(p.strip()) <= 80][:12]


def _extract_abstract_from_text(first_pages_text: str) -> str:
    match = re.search(
        r"\babstract\b[\s:.\n]+(.{80,1500}?)(?:\n\s*(?:\d+\.?\s+)?introduction\b|\n\n\n)",
        first_pages_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return re.sub(r"\s+", " ", match.group(1)).strip()
    return re.sub(r"\s+", " ", first_pages_text[:500]).strip()


def _split_into_chunks(
    text: str,
    chunk_size: int = 1400,
    chunk_overlap: int = 220,
) -> list[tuple[int, int, str]]:
    """Split text into overlapping sentence/paragraph-aware chunks."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [(0, len(text), text)]

    chunks: list[tuple[int, int, str]] = []
    start = 0
    total = len(text)

    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            # Prefer breaking on paragraph, then sentence, then space
            break_pos = text.rfind("\n\n", start + chunk_size // 2, end)
            if break_pos == -1:
                break_pos = text.rfind(". ", start + chunk_size // 2, end)
                if break_pos != -1:
                    break_pos += 1
            if break_pos == -1:
                break_pos = text.rfind(" ", start + chunk_size // 2, end)
            if break_pos > start:
                end = break_pos

        snippet = text[start:end].strip()
        if snippet:
            chunks.append((start, end, snippet))
        if end >= total:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def parse_pdf_to_paper_and_chunks(
    pdf_path: Path,
    *,
    paper_label: str,
    original_filename: str | None = None,
    source: str = "upload",
    title_override: str | None = None,
    authors_override: list[str] | None = None,
    year_override: int | None = None,
    abstract_override: str | None = None,
    arxiv_id: str | None = None,
    pdf_url: str | None = None,
    chunk_size: int = 1400,
    chunk_overlap: int = 220,
) -> tuple[PaperMetadata, list[ChunkRecord]]:
    """Parse a PDF file page-by-page using PyMuPDF and produce metadata + chunks."""
    file_bytes = pdf_path.read_bytes()
    digest = hashlib.sha256(file_bytes).hexdigest()[:12]
    paper_id = f"arxiv_{arxiv_id.replace('/', '_')}" if arxiv_id else f"pdf_{digest}"

    doc = fitz.open(str(pdf_path))
    try:
        page_count = len(doc)
        current_section = "Front Matter"
        chunks: list[ChunkRecord] = []
        first_pages_accum: list[str] = []
        chunk_counter = 1

        for page_index in range(page_count):
            page = doc[page_index]
            page_number = page_index + 1
            raw_text = page.get_text("text") or ""
            cleaned = _clean_text(raw_text)
            if not cleaned:
                continue

            if page_number <= 2:
                first_pages_accum.append(cleaned)

            current_section = _detect_section_hint(cleaned, current_section)
            page_chunks = _split_into_chunks(
                cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for char_start, char_end, snippet in page_chunks:
                section_hint = _detect_section_hint(snippet, current_section)
                current_section = section_hint
                chunk_id = f"{paper_label}_p{page_number}_c{chunk_counter}"
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        paper_id=paper_id,
                        paper_label=paper_label,
                        page_number=page_number,
                        section_hint=section_hint,
                        text=snippet,
                        char_start=char_start,
                        char_end=char_end,
                    )
                )
                chunk_counter += 1

        first_text = "\n\n".join(first_pages_accum)
        title = (title_override or "").strip() or _extract_title_from_pdf(
            doc, original_filename or pdf_path.name
        )
        authors = authors_override if authors_override else _extract_authors_from_pdf(doc)
        year = year_override if year_override else _extract_year(first_text)
        abstract = (abstract_override or "").strip() or _extract_abstract_from_text(first_text)
    finally:
        doc.close()

    metadata = PaperMetadata(
        paper_id=paper_id,
        label=paper_label,
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        arxiv_id=arxiv_id,
        pdf_url=pdf_url,
        source="arxiv" if source == "arxiv" else "upload",
        filename=original_filename or pdf_path.name,
        page_count=page_count,
        chunk_count=len(chunks),
    )
    return metadata, chunks
