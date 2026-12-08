"""Four ways to search the same vectors.

Each backend takes the chunk vectors, builds its index, and returns the indices
of the best matches for a query. All four use cosine similarity on unit-length
vectors. Chroma and Qdrant use approximate indexes, so they may miss a few
results that exact search finds. The benchmark measures how often that happens.
"""
from __future__ import annotations

import uuid

import chromadb
import faiss
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


class NumpyBackend:
    """Exact brute-force search. Serves as the reference for the other backends."""

    name = "numpy (exact)"

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, query: np.ndarray, k: int) -> list[int]:
        scores = self.vectors @ np.asarray(query, dtype=np.float32)
        return [int(i) for i in np.argsort(-scores)[:k]]


class FaissBackend:
    """Exact search with FAISS, which stores the vectors in an optimized index."""

    name = "FAISS (exact)"

    def __init__(self, vectors: np.ndarray) -> None:
        data = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index = faiss.IndexFlatIP(data.shape[1])  # inner product = cosine on unit vectors
        self.index.add(data)

    def search(self, query: np.ndarray, k: int) -> list[int]:
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        _, ids = self.index.search(q, k)
        return [int(i) for i in ids[0] if i != -1]


class ChromaBackend:
    """ChromaDB in memory, using an approximate HNSW index with cosine distance."""

    name = "ChromaDB (approximate)"

    def __init__(self, vectors: np.ndarray) -> None:
        self.client = chromadb.EphemeralClient()
        # A unique name keeps collections from clashing if several backends exist in one process.
        self.collection = self.client.create_collection(
            name=f"bench_{uuid.uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        data = np.asarray(vectors, dtype=np.float32)
        for start in range(0, len(data), 1000):
            batch = data[start:start + 1000]
            self.collection.add(
                ids=[str(i) for i in range(start, start + len(batch))],
                embeddings=batch.tolist(),
            )

    def search(self, query: np.ndarray, k: int) -> list[int]:
        result = self.collection.query(
            query_embeddings=[np.asarray(query, dtype=np.float32).tolist()],
            n_results=k,
        )
        return [int(i) for i in result["ids"][0]]


class QdrantBackend:
    """Qdrant running in memory, with an approximate HNSW index and cosine distance."""

    name = "Qdrant (approximate)"
    collection = "bench"

    def __init__(self, vectors: np.ndarray) -> None:
        data = np.asarray(vectors, dtype=np.float32)
        self.client = QdrantClient(":memory:")
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(size=data.shape[1], distance=Distance.COSINE),
        )
        points = [PointStruct(id=i, vector=v.tolist()) for i, v in enumerate(data)]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query: np.ndarray, k: int) -> list[int]:
        response = self.client.query_points(
            collection_name=self.collection,
            query=np.asarray(query, dtype=np.float32).tolist(),
            limit=k,
        )
        return [int(p.id) for p in response.points]


BACKENDS = [NumpyBackend, FaissBackend, ChromaBackend, QdrantBackend]