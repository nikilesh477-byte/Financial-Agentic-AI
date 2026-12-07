"""A simple in-memory vector store with cosine-similarity search.

Vectors are unit length, so cosine similarity reduces to a dot product.
This is the baseline. Phase 6 compares FAISS, ChromaDB, and Qdrant on the same data.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from backend.rag.chunking import Chunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks and vectors must match")
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar to the query, best first, with their scores."""
        if not self.chunks:
            return []
        scores = self.vectors @ np.asarray(query_vector, dtype=np.float32)
        k = min(k, len(self.chunks))
        best = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.vectors)
        records = [asdict(c) for c in self.chunks]
        (folder / "chunks.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, folder: Path) -> VectorStore:
        vectors = np.load(folder / "vectors.npy")
        records = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return cls([Chunk(**r) for r in records], vectors)