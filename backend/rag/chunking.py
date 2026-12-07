"""Split page text into overlapping chunks.

Each chunk keeps its page number, so every answer can cite the page it came from.
Chunks never cross page boundaries, which keeps those citations accurate.

Run from the project root to preview the chunks from your PDF:
    python -m backend.rag.chunking
or pass a different file:
    python -m backend.rag.chunking "data\\raw\\other_report.pdf"
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from backend.rag.pdf_loader import DEFAULT_PDF, PageText, load_pdf

DEFAULT_CHUNK_SIZE = 1000  # characters per chunk
DEFAULT_OVERLAP = 150      # characters repeated at the start of the next chunk
LOOKBACK = 120             # how far back to look for a clean break point


@dataclass(frozen=True)
class Chunk:
    chunk_id: str    # unique within the document, e.g. "p12-c0"
    page: int        # PDF page number used in citations
    text: str
    start_char: int  # offset of this chunk within its page's text


def _find_break(text: str, start: int, end: int) -> int:
    """Prefer ending a chunk just after a sentence or a space, not in the middle of a word."""
    if end >= len(text):
        return len(text)
    window_start = max(start + 1, end - LOOKBACK)
    for separator in (". ", "\n", " "):
        pos = text.rfind(separator, window_start, end)
        if pos != -1:
            return pos + len(separator)
    return end


def _align_to_word(text: str, position: int, limit: int) -> int:
    """Move a start position forward to just after the next space before `limit`,
    so an overlap never begins in the middle of a word. If there is no space in
    that range, return the original position."""
    position = max(position, 0)
    space = text.find(" ", position, limit)
    return space + 1 if space != -1 else position


def chunk_page(page: PageText, size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Split one page into chunks. Overlap means the end of one chunk is repeated
    at the start of the next, so a sentence cut at a boundary still appears whole somewhere."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Need size > 0 and 0 <= overlap < size")

    text = page.text.strip()
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        cut = _find_break(text, start, end)
        piece = text[start:cut].strip()
        if piece:
            chunks.append(Chunk(
                chunk_id=f"p{page.page_number}-c{len(chunks)}",
                page=page.page_number,
                text=piece,
                start_char=start,
            ))
        if cut >= len(text):
            break
        next_start = _align_to_word(text, cut - overlap, cut)
        start = next_start if next_start > start else cut
    return chunks


def chunk_document(pages: list[PageText], size: int = DEFAULT_CHUNK_SIZE,
                   overlap: int = DEFAULT_OVERLAP) -> list[Chunk]:
    """Chunk every page separately, so no chunk spans two pages."""
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(chunk_page(page, size, overlap))
    return chunks


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF
    doc = load_pdf(path)
    chunks = chunk_document(doc.pages)

    print(f"File: {doc.filename}")
    print(f"Title: {doc.metadata['title'] or '(none)'}   Pages: {doc.metadata['page_count']}")
    print(f"Pages with text: {len(doc.pages)}   "
          f"Pages without text: {doc.pages_without_text or 'none'}")
    print(f"Chunks created: {len(chunks)}")
    for chunk in chunks[:2]:
        print(f"\n[{chunk.chunk_id}] PDF page {chunk.page}")
        print(chunk.text[:200] + "...")


if __name__ == "__main__":
    main()