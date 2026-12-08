"""Search the annual report for a phrase and show every page where it appears.

Run from the project root:
    python -m backend.rag.find_in_pdf "48 per share"
    python -m backend.rag.find_in_pdf "total dividend" --page 18
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypdf import PdfReader

from backend.rag.pdf_loader import DEFAULT_PDF


def search_pages(page_texts: dict[int, str], phrase: str,
                 width: int = 120) -> list[tuple[int, str]]:
    """Return (PDF page, snippet) for every match. Matching ignores case, and any
    run of spaces or line breaks in the PDF text counts as a single space."""
    words = phrase.split()
    if not words:
        raise ValueError("phrase must not be empty")
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words), re.IGNORECASE)

    hits: list[tuple[int, str]] = []
    for page in sorted(page_texts):
        text = " ".join(page_texts[page].split())
        for match in pattern.finditer(text):
            start = max(0, match.start() - width)
            end = min(len(text), match.end() + width)
            hits.append((page, text[start:end]))
    return hits


def load_page_texts(path: Path = DEFAULT_PDF) -> dict[int, str]:
    reader = PdfReader(str(path))
    return {number: (page.extract_text() or "")
            for number, page in enumerate(reader.pages, start=1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Find a phrase in the annual report.")
    parser.add_argument("phrase", help='the words to search for, in quotes, e.g. "48 per share"')
    parser.add_argument("--page", type=int, help="only show matches on this PDF page")
    args = parser.parse_args()

    hits = search_pages(load_page_texts(), args.phrase)
    if args.page is not None:
        hits = [(page, snippet) for page, snippet in hits if page == args.page]
    if not hits:
        where = f" on PDF page {args.page}" if args.page is not None else ""
        print(f"'{args.phrase}' was not found{where}.")
        return

    pages = sorted({page for page, _ in hits})
    print(f"'{args.phrase}' appears on PDF pages: {', '.join(str(p) for p in pages)}\n")
    for page, snippet in hits:
        print(f"PDF page {page}: ...{snippet}...\n")


if __name__ == "__main__":
    main()