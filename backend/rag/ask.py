"""Ask a question about the annual report and get a cited answer.

Run from the project root:
    python -m backend.rag.ask "How many employees does the company have?"
"""
from __future__ import annotations

import logging
import sys

from backend.rag.answer import answer_question
from backend.rag.embeddings import SentenceTransformerEmbedder
from backend.rag.ingest import get_index
from backend.services.llm_client import generate_text


def main() -> None:
    logging.basicConfig(level="WARNING", format="%(levelname)s | %(message)s")
    if len(sys.argv) < 2:
        print('Usage: python -m backend.rag.ask "your question"')
        return

    question = " ".join(sys.argv[1:])
    embedder = SentenceTransformerEmbedder()
    store = get_index(embedder)
    result = answer_question(question, store, embedder, generate_text)

    print(f"\nQuestion: {question}\n")
    print(result.answer)

    print("\nSources retrieved:")
    for source in result.sources:
        print(f"  PDF page {source.page}  (similarity {source.score:.3f})")
        print(f"    {source.excerpt[:120]}...")

    if result.unsupported_figures:
        print("\nFigure check: these figures do not appear on the page the answer cites.")
        print("Verify them in the PDF before relying on them:")
        for problem in result.unsupported_figures:
            pages = ", ".join(str(p) for p in problem["cited_pages"])
            print(f"  {', '.join(problem['figures'])}  cited to PDF page {pages}")

    if result.unsupported_citations:
        print(f"\nWarning: the answer cites pages that were not retrieved: "
              f"{result.unsupported_citations}")
    elif result.found and not result.cited_pages:
        print("\nWarning: the answer has no page citations.")


if __name__ == "__main__":
    main()