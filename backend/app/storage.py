"""Persistent local JSON + NumPy cosine-similarity vector store.

Designed specifically for clean zero-build-error operation on Python 3.13
where ChromaDB / onnxruntime C++ wheels are often unavailable.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.schemas import ChunkRecord, PaperMetadata


class LocalPaperStore:
    """Thread-safe persistent store for papers, chunks, and dense embeddings."""

    BACKEND_NAME = "local-json-numpy"

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = Path(store_dir) if store_dir else get_settings().store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.papers_file = self.store_dir / "papers.json"
        self.chunks_file = self.store_dir / "chunks.json"
        self.vectors_file = self.store_dir / "vectors.npz"
        self._lock = threading.RLock()

        self._papers: dict[str, PaperMetadata] = {}
        self._chunks: list[ChunkRecord] = []
        self._vector_chunk_ids: list[str] = []
        self._vectors: np.ndarray | None = None  # shape: (N, D), float32, L2-normalized

        self._load()

    def _load(self) -> None:
        with self._lock:
            if self.papers_file.exists():
                raw_papers = json.loads(self.papers_file.read_text(encoding="utf-8"))
                self._papers = {
                    pid: PaperMetadata.model_validate(meta) for pid, meta in raw_papers.items()
                }
            if self.chunks_file.exists():
                raw_chunks = json.loads(self.chunks_file.read_text(encoding="utf-8"))
                self._chunks = [ChunkRecord.model_validate(c) for c in raw_chunks]
            if self.vectors_file.exists():
                data = np.load(self.vectors_file, allow_pickle=False)
                self._vector_chunk_ids = [str(x) for x in data["chunk_ids"].tolist()]
                vecs = data["vectors"].astype(np.float32)
                self._vectors = vecs if vecs.size > 0 else None

    def _persist(self) -> None:
        self.papers_file.write_text(
            json.dumps(
                {pid: p.model_dump() for pid, p in self._papers.items()},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.chunks_file.write_text(
            json.dumps([c.model_dump() for c in self._chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if self._vectors is not None and len(self._vector_chunk_ids) > 0:
            np.savez(
                self.vectors_file,
                chunk_ids=np.array(self._vector_chunk_ids, dtype=str),
                vectors=self._vectors.astype(np.float32),
            )
        elif self.vectors_file.exists():
            self.vectors_file.unlink()

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return matrix / norms

    def allocate_next_label(self) -> str:
        with self._lock:
            existing_nums: set[int] = set()
            for paper in self._papers.values():
                if paper.label.startswith("P") and paper.label[1:].isdigit():
                    existing_nums.add(int(paper.label[1:]))
            idx = 1
            while idx in existing_nums:
                idx += 1
            return f"P{idx}"

    def add_paper(
        self,
        paper: PaperMetadata,
        chunks: list[ChunkRecord],
        embeddings: list[list[float]] | None = None,
    ) -> PaperMetadata:
        with self._lock:
            # Remove any existing version of the same paper_id cleanly
            if paper.paper_id in self._papers:
                self._delete_unlocked(paper.paper_id)

            has_emb = False
            if embeddings is not None and len(embeddings) == len(chunks) and len(embeddings) > 0:
                new_mat = self._normalize(np.array(embeddings, dtype=np.float32))
                new_ids = [c.chunk_id for c in chunks]
                if self._vectors is None or self._vectors.shape[0] == 0:
                    self._vectors = new_mat
                    self._vector_chunk_ids = new_ids
                    has_emb = True
                elif self._vectors.shape[1] == new_mat.shape[1]:
                    self._vectors = np.vstack([self._vectors, new_mat])
                    self._vector_chunk_ids.extend(new_ids)
                    has_emb = True

            paper = paper.model_copy(
                update={
                    "chunk_count": len(chunks),
                    "has_embeddings": has_emb,
                }
            )
            self._papers[paper.paper_id] = paper
            self._chunks.extend(chunks)
            self._persist()
            return paper

    def _delete_unlocked(self, paper_id: str) -> bool:
        if paper_id not in self._papers:
            return False
        removed_chunk_ids = {c.chunk_id for c in self._chunks if c.paper_id == paper_id}
        self._chunks = [c for c in self._chunks if c.paper_id != paper_id]

        if self._vectors is not None and self._vector_chunk_ids:
            keep_indices = [
                i for i, cid in enumerate(self._vector_chunk_ids) if cid not in removed_chunk_ids
            ]
            if keep_indices:
                self._vectors = self._vectors[keep_indices]
                self._vector_chunk_ids = [self._vector_chunk_ids[i] for i in keep_indices]
            else:
                self._vectors = None
                self._vector_chunk_ids = []

        del self._papers[paper_id]
        return True

    def delete_paper(self, paper_id: str) -> bool:
        with self._lock:
            removed = self._delete_unlocked(paper_id)
            if removed:
                self._persist()
            return removed

    def list_papers(self) -> list[PaperMetadata]:
        with self._lock:
            return sorted(self._papers.values(), key=lambda p: p.added_at)

    def get_paper(self, paper_id: str) -> PaperMetadata | None:
        with self._lock:
            return self._papers.get(paper_id)

    def find_by_arxiv_id(self, arxiv_id: str) -> PaperMetadata | None:
        base_id = arxiv_id.split("v")[0]
        with self._lock:
            for paper in self._papers.values():
                if paper.arxiv_id and paper.arxiv_id.split("v")[0] == base_id:
                    return paper
            return None

    def get_chunks(self, paper_ids: set[str] | None = None) -> list[ChunkRecord]:
        with self._lock:
            if not paper_ids:
                return list(self._chunks)
            return [c for c in self._chunks if c.paper_id in paper_ids]

    def get_chunk_by_id(self, chunk_id: str) -> ChunkRecord | None:
        with self._lock:
            for chunk in self._chunks:
                if chunk.chunk_id == chunk_id:
                    return chunk
            return None

    def get_chunks_for_label_page(self, paper_label: str, page_number: int) -> list[ChunkRecord]:
        with self._lock:
            return [
                c
                for c in self._chunks
                if c.paper_label.upper() == paper_label.upper() and c.page_number == page_number
            ]

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "paper_count": len(self._papers),
                "chunk_count": len(self._chunks),
                "vector_count": len(self._vector_chunk_ids),
                "backend": self.BACKEND_NAME,
            }

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 12,
        paper_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (chunk_id, cosine_similarity) pairs sorted descending."""
        with self._lock:
            if self._vectors is None or self._vectors.shape[0] == 0:
                return []
            q = np.array(query_embedding, dtype=np.float32)
            if q.shape[0] != self._vectors.shape[1]:
                return []
            norm = float(np.linalg.norm(q))
            if norm == 0.0:
                return []
            q = q / norm

            scores = self._vectors @ q  # cosine similarity since rows are normalized
            allowed_ids: set[str] | None = None
            if paper_ids:
                allowed_ids = {c.chunk_id for c in self._chunks if c.paper_id in paper_ids}

            ranked = np.argsort(-scores)
            results: list[tuple[str, float]] = []
            for idx in ranked:
                cid = self._vector_chunk_ids[int(idx)]
                if allowed_ids is not None and cid not in allowed_ids:
                    continue
                results.append((cid, float(scores[int(idx)])))
                if len(results) >= top_k:
                    break
            return results


_STORE_INSTANCE: LocalPaperStore | None = None


def get_store() -> LocalPaperStore:
    global _STORE_INSTANCE
    if _STORE_INSTANCE is None:
        _STORE_INSTANCE = LocalPaperStore()
    return _STORE_INSTANCE
