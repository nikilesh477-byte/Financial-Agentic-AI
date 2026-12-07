"""Build the search index for the annual report and run a sample question.

Run from the project root:
    python -m backend.rag.ingest
or ask your own question:
    python -m backend.rag.ingest "How many employees does the company have?"

The first run embeds every chunk and saves the index to data/processed/.
Later runs load the saved index, so they finish in seconds.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from backend.financial_analysis.data_loader import PROJECT_ROOT
from backend.rag.chunking import chunk_document
from backend.rag.embeddings import (
    Embedder,
    SentenceTransformerEmbedder,
    embed_passages,
    embed_query,
)
from backend.rag.pdf_loader import DEFAULT_PDF, load_pdf
from backend.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "annual_report_index"
DEFAULT_QUESTION = "What was total revenue?"


def build_index(embedder: Embedder, pdf_path: Path = DEFAULT_PDF,
                index_dir: Path = INDEX_DIR) -> VectorStore:
    """Read the PDF, chunk it, embed every chunk, and save the index."""
    doc = load_pdf(pdf_path)
    chunks = chunk_document(doc.pages)
    logger.info("Embedding %d chunks. This takes a few minutes on a laptop CPU.", len(chunks))
    store = VectorStore(chunks, embed_passages(embedder, [c.text for c in chunks]))
    store.save(index_dir)
    logger.info("Saved index to %s", index_dir)
    return store


def get_index(embedder: Embedder, index_dir: Path = INDEX_DIR) -> VectorStore:
    """Load the saved index if it exists, otherwise build it."""
    if (index_dir / "vectors.npy").exists():
        return VectorStore.load(index_dir)
    return build_index(embedder, index_dir=index_dir)


def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION

    embedder = SentenceTransformerEmbedder()
    store = get_index(embedder)
    print(f"Index contains {len(store)} chunks.\n")

    print(f"Question: {question}\n")
    for chunk, score in store.search(embed_query(embedder, question), k=5):
        print(f"[{chunk.chunk_id}] PDF page {chunk.page}   similarity {score:.3f}")
        print(f"  {' '.join(chunk.text.split())[:200]}...\n")


if __name__ == "__main__":
    main()