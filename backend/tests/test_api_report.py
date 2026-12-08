"""Tests for the report endpoints. None of them calls Gemini or downloads the embedding model."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from backend.api import routes
from backend.config import settings
from backend.financial_analysis.data_loader import PROJECT_ROOT
from backend.main import app
from backend.rag.chunking import Chunk
from backend.rag.vector_store import VectorStore
from backend.services import report_service

client = TestClient(app)
REAL_REPORT = PROJECT_ROOT / "data" / "raw" / "annual_report.pdf"
VOCAB = {"revenue": 0, "employees": 1, "cash": 2}


class FakeEmbedder:
    """Counts a few known words, so the tests need neither Gemini nor the embedding model."""

    def encode(self, texts):
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                key = word.strip(".,:?")
                if key in VOCAB:
                    out[row, VOCAB[key]] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Point every report file at a temporary folder, so the real report is never touched."""
    processed = tmp_path / "processed"
    index_dir = processed / "annual_report_index"
    monkeypatch.setattr(report_service, "INDEX_DIR", index_dir)
    monkeypatch.setattr(report_service, "METADATA_PATH", processed / "active_report.json")
    monkeypatch.setattr(report_service, "UPLOAD_PATH", tmp_path / "raw" / "uploaded_report.pdf")
    monkeypatch.setattr(report_service, "_store", None)
    monkeypatch.setattr(report_service, "get_embedder", lambda: FakeEmbedder())
    return index_dir


def make_store(index_dir):
    chunks = [
        Chunk("p40-c0", 40, "The company had 2,52,753 employees.", 0),
        Chunk("p10-c0", 10, "Revenue grew strongly this year.", 0),
    ]
    VectorStore(chunks, FakeEmbedder().encode([c.text for c in chunks])).save(index_dir)


def blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# ---------- retrieval ----------

def test_retrieve_returns_the_closest_page(isolated):
    make_store(isolated)
    response = client.post("/retrieve", json={"question": "How many employees?", "k": 1})
    assert response.status_code == 200
    assert response.json()["passages"][0]["page"] == 40


def test_retrieve_needs_a_loaded_report(isolated):
    response = client.post("/retrieve", json={"question": "How many employees?"})
    assert response.status_code == 503
    assert "POST /report" in response.json()["detail"]


# ---------- report info ----------

def test_report_info_needs_a_loaded_report(isolated):
    assert client.get("/report").status_code == 503


def test_report_info_describes_the_original_index(isolated):
    make_store(isolated)
    body = client.get("/report").json()
    assert body["filename"] == "annual_report.pdf"
    assert "Phase 5" in body["note"]


# ---------- upload ----------

def test_upload_rejects_non_pdf(isolated):
    response = client.post("/report", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 422
    assert "not a PDF" in response.json()["detail"]


def test_upload_rejects_blank_pdf(isolated):
    response = client.post(
        "/report", files={"file": ("blank.pdf", blank_pdf(), "application/pdf")}
    )
    assert response.status_code == 422
    assert "No extractable text" in response.json()["detail"]


def test_invalid_upload_keeps_the_current_report(isolated):
    make_store(isolated)
    client.post("/report", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert len(VectorStore.load(isolated)) == 2


def test_upload_rejects_files_over_the_size_limit(isolated, monkeypatch):
    monkeypatch.setattr(report_service, "MAX_PDF_BYTES", 100)
    response = client.post(
        "/report", files={"file": ("big.pdf", b"%PDF-" + b"x" * 200, "application/pdf")}
    )
    assert response.status_code == 413


@pytest.mark.skipif(not REAL_REPORT.exists(), reason="annual report not downloaded")
def test_replacing_with_the_real_report(isolated):
    response = client.post(
        "/report",
        files={"file": ("annual_report.pdf", REAL_REPORT.read_bytes(), "application/pdf")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["page_count"] == 383
    assert body["chunk_count"] > 1000
    assert (isolated / "vectors.npy").exists()


# ---------- chat ----------

def test_chat_needs_a_key(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "")
    response = client.post("/chat", json={"question": "How many employees?"})
    assert response.status_code == 503
    assert "LLM_API_KEY" in response.json()["detail"]


def test_chat_returns_answer_and_tools(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(
        routes,
        "run_agent",
        lambda question: {"answer": "2.0", "tools_used": ["financial_calculator"]},
    )
    response = client.post("/chat", json={"question": "Calculate the current ratio"})
    assert response.status_code == 200
    assert response.json() == {"answer": "2.0", "tools_used": ["financial_calculator"]}


def test_chat_reports_model_failures_as_503(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_key", "test-key")

    def failing_agent(question):
        raise RuntimeError("quota exhausted")

    monkeypatch.setattr(routes, "run_agent", failing_agent)
    response = client.post("/chat", json={"question": "How many employees?"})
    assert response.status_code == 503
    assert "RuntimeError" in response.json()["detail"]