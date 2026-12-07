"""Turn text into embedding vectors.

An embedding is a list of 384 numbers that captures what a passage is about.
Passages with similar meaning get vectors that point in similar directions, so
we can rank them by cosine similarity.

The model (about 130 MB) downloads once on first use, then runs offline on the CPU.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dimensions, 512-token input limit
EMBEDDING_DIM = 384

# BGE models expect this prefix on search questions, but not on the passages themselves.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Anything with an encode() method that turns texts into unit-length vectors."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps the sentence-transformers model. Loads it on first use, then reuses it."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            # Imported here, so code that doesn't embed anything never loads the library.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        vectors = self._load().encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def embed_passages(embedder: Embedder, texts: list[str]) -> np.ndarray:
    """Embed document chunks. No prefix here: the prefix is only for questions."""
    return embedder.encode(texts)


def embed_query(embedder: Embedder, question: str) -> np.ndarray:
    """Embed a question, adding the prefix the model was trained to expect."""
    return embedder.encode([QUERY_PREFIX + question])[0]