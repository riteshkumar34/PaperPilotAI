"""Accurate BibTeX entry generator from indexed paper metadata."""

from __future__ import annotations

import re

from app.schemas import PaperMetadata


def _escape_bibtex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    out = value.strip()
    for char, esc in replacements.items():
        out = out.replace(char, esc)
    return out


def _make_cite_key(paper: PaperMetadata) -> str:
    first_author = "unknown"
    if paper.authors:
        tokens = re.findall(r"[A-Za-z]+", paper.authors[0])
        if tokens:
            first_author = tokens[-1].lower()
    year = str(paper.year or "nd")
    title_words = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]+", paper.title)
        if w.lower() not in {"a", "an", "the", "of", "for", "in", "on", "with", "and", "to"}
    ]
    keyword = title_words[0] if title_words else paper.label.lower()
    return f"{first_author}{year}{keyword}"


def generate_bibtex_entry(paper: PaperMetadata, used_keys: set[str] | None = None) -> tuple[str, str]:
    """Generate a single BibTeX entry and return (cite_key, bibtex_text)."""
    base_key = _make_cite_key(paper)
    cite_key = base_key
    if used_keys is not None:
        suffix = ord("a")
        while cite_key in used_keys:
            cite_key = f"{base_key}{chr(suffix)}"
            suffix += 1
        used_keys.add(cite_key)

    entry_type = "article" if paper.venue and not paper.arxiv_id else "misc"
    if paper.arxiv_id and not paper.venue:
        entry_type = "article"

    authors = " and ".join(_escape_bibtex(a) for a in paper.authors) if paper.authors else "Unknown Author"
    fields: list[tuple[str, str]] = [
        ("title", "{" + _escape_bibtex(paper.title) + "}"),
        ("author", authors),
    ]
    if paper.year:
        fields.append(("year", str(paper.year)))
    if paper.venue:
        fields.append(("journal", _escape_bibtex(paper.venue)))
    elif paper.arxiv_id:
        fields.append(("journal", f"arXiv preprint arXiv:{paper.arxiv_id}"))
    if paper.arxiv_id:
        fields.append(("eprint", paper.arxiv_id))
        fields.append(("archivePrefix", "arXiv"))
    if paper.pdf_url:
        fields.append(("url", paper.pdf_url))
    if paper.abstract:
        short_abs = " ".join(paper.abstract.split())[:600]
        fields.append(("abstract", _escape_bibtex(short_abs)))

    body = ",\n".join(f"  {k:<13} = {{{v}}}" for k, v in fields)
    return cite_key, f"@{entry_type}{{{cite_key},\n{body}\n}}"


def generate_bibtex_bundle(papers: list[PaperMetadata]) -> tuple[str, list[dict[str, str]]]:
    """Generate a combined BibTeX string for multiple papers."""
    used_keys: set[str] = set()
    blocks: list[str] = []
    entries: list[dict[str, str]] = []
    for paper in papers:
        cite_key, block = generate_bibtex_entry(paper, used_keys)
        blocks.append(block)
        entries.append(
            {
                "paper_id": paper.paper_id,
                "label": paper.label,
                "cite_key": cite_key,
                "title": paper.title,
            }
        )
    return "\n\n".join(blocks), entries
