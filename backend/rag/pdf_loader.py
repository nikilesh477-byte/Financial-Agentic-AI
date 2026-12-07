"""Read a PDF into page-by-page text, plus basic metadata.

Page numbers are the PDF's own page order: page 1 is the first page of the file.
A report with a cover or contents pages may print different numbers on the page,
so citations say "PDF page N" to avoid confusion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from backend.financial_analysis.data_loader import PROJECT_ROOT

DEFAULT_PDF = PROJECT_ROOT / "data" / "raw" / "annual_report.pdf"


class PDFLoadError(ValueError):
    """Raised when a file is not a readable PDF or has no extractable text."""


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based position in the PDF
    text: str


@dataclass
class LoadedPDF:
    filename: str
    metadata: dict
    pages: list[PageText]
    pages_without_text: list[int] = field(default_factory=list)


def _clean(value) -> str | None:
    text = str(value).strip() if value else ""
    return text or None


def load_pdf(path: Path = DEFAULT_PDF) -> LoadedPDF:
    """Extract the text of every page that has any, and record the pages that don't."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found at {path}. Download the annual report and save it in data/raw/."
        )
    if path.suffix.lower() != ".pdf":
        raise PDFLoadError(f"Expected a .pdf file, got '{path.name}'.")

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise PDFLoadError("This PDF is password-protected. Save an unlocked copy and try again.")

    info = reader.metadata or {}
    metadata = {
        "title": _clean(info.get("/Title")),
        "author": _clean(info.get("/Author")),
        "page_count": len(reader.pages),
    }

    pages: list[PageText] = []
    empty: list[int] = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(PageText(page_number=number, text=text))
        else:
            empty.append(number)

    if not pages:
        raise PDFLoadError(
            "No extractable text found. The PDF may be scanned images, which this "
            "project does not read yet."
        )
    return LoadedPDF(filename=path.name, metadata=metadata, pages=pages,
                     pages_without_text=empty)