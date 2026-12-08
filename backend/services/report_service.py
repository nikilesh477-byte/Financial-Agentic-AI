"""The annual report the system uses, and how a new upload replaces it.

Only one report is active at a time. A new upload is indexed in a staging folder
first, and the old index is swapped out only after the new one is complete, so a
failed upload leaves the current report in place.
"""
from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from functools import lru_cache

from backend.financial_analysis.data_loader import PROJECT_ROOT
from backend.rag.chunking import chunk_document
from backend.rag.embeddings import Embedder, SentenceTransformerEmbedder, embed_passages
from backend.rag.pdf_loader import load_pdf
from backend.rag.vector_store import VectorStore

logger = logging.getLogger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INDEX_DIR = PROCESSED_DIR / "annual_report_index"
METADATA_PATH = PROCESSED_DIR / "active_report.json"
UPLOAD_PATH = PROJECT_ROOT / "data" / "raw" / "uploaded_report.pdf"
MAX_PDF_BYTES = 25 * 1024 * 1024
PDF_SIGNATURE = b"%PDF-"

_store: VectorStore | None = None


class ReportError(ValueError):
    """The uploaded file cannot be used as a report. The message says why."""


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """One embedding model, shared by uploads, search, and the agent."""
    return SentenceTransformerEmbedder()


def active_index() -> VectorStore:
    """The current report's index. Read from disk once, then kept in memory."""
    global _store
    if _store is None:
        if not (INDEX_DIR / "vectors.npy").exists():
            raise FileNotFoundError("No report is loaded. Upload one with POST /report.")
        _store = VectorStore.load(INDEX_DIR)
    return _store


def report_info() -> dict:
    """Details of the loaded report. Describes the Phase 5 index if no upload has replaced it."""
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if (INDEX_DIR / "vectors.npy").exists():
        return {
            "filename": "annual_report.pdf",
            "note": "Original report from Phase 5. Upload a report to replace it.",
        }
    raise FileNotFoundError("No report is loaded. Upload one with POST /report.")


def _swap_index(store: VectorStore) -> None:
    """Save the new index beside the old one, then swap the two folders."""
    staging = INDEX_DIR.with_name(INDEX_DIR.name + "_staging")
    previous = INDEX_DIR.with_name(INDEX_DIR.name + "_previous")
    for folder in (staging, previous):
        if folder.exists():
            shutil.rmtree(folder)
    store.save(staging)
    if INDEX_DIR.exists():
        INDEX_DIR.rename(previous)
    staging.rename(INDEX_DIR)
    if previous.exists():
        shutil.rmtree(previous)


def replace_report(data: bytes, filename: str, embedder: Embedder) -> dict:
    """Index a new PDF and make it the active report. Raises ReportError if it can't be used."""
    global _store
    if not data.startswith(PDF_SIGNATURE):
        raise ReportError("The file is not a PDF. Upload an annual report in PDF format.")

    temp_pdf = UPLOAD_PATH.with_name("uploaded_report_temp.pdf")
    temp_pdf.parent.mkdir(parents=True, exist_ok=True)
    temp_pdf.write_bytes(data)
    try:
        doc = load_pdf(temp_pdf)
    except Exception as exc:  # the PDF reader raises several error types for bad files
        temp_pdf.unlink(missing_ok=True)
        raise ReportError(f"Could not read this PDF: {exc}") from exc

    chunks = chunk_document(doc.pages)
    logger.info("Indexing %s: %d pages, %d chunks", filename, len(doc.pages), len(chunks))
    store = VectorStore(chunks, embed_passages(embedder, [c.text for c in chunks]))

    _swap_index(store)
    temp_pdf.replace(UPLOAD_PATH)
    meta = {
        "filename": filename,
        "title": doc.metadata.get("title"),
        "page_count": doc.metadata["page_count"],
        "pages_with_text": len(doc.pages),
        "chunk_count": len(chunks),
        "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _store = store
    return meta