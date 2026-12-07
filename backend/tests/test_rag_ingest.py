import pytest
from pypdf import PdfWriter

from backend.rag.chunking import chunk_document, chunk_page
from backend.rag.pdf_loader import PageText, PDFLoadError, load_pdf


# ---------- PDF loading ----------

def test_missing_pdf_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/raw"):
        load_pdf(tmp_path / "nope.pdf")


def test_non_pdf_file_is_rejected(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(PDFLoadError, match="pdf"):
        load_pdf(path)


def test_blank_pdf_is_reported_as_having_no_text(tmp_path):
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as fh:
        writer.write(fh)
    with pytest.raises(PDFLoadError, match="No extractable text"):
        load_pdf(path)


# ---------- chunking ----------

def test_short_page_becomes_one_chunk():
    chunks = chunk_page(PageText(3, "Revenue grew 8 percent."), size=1000, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].page == 3
    assert chunks[0].text == "Revenue grew 8 percent."


def test_long_page_is_split_with_overlap():
    text = " ".join(f"Sentence {i} discusses liquidity and cash flow." for i in range(200))
    chunks = chunk_page(PageText(1, text), size=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[0].text.startswith("Sentence 0 ")
    assert "Sentence 199" in chunks[-1].text
    # Overlap: the second chunk starts before the first one ends.
    assert chunks[1].start_char < chunks[0].start_char + len(chunks[0].text)


def test_split_prefers_a_sentence_boundary():
    text = "A" * 300 + ". " + "B" * 300
    chunks = chunk_page(PageText(1, text), size=320, overlap=0)
    assert chunks[0].text.endswith(".")


def test_empty_page_produces_no_chunks():
    assert chunk_page(PageText(1, "   \n  "), size=100, overlap=10) == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError, match="overlap"):
        chunk_page(PageText(1, "some text"), size=100, overlap=100)


def test_chunks_never_cross_pages_and_ids_are_unique():
    pages = [
        PageText(1, "First page. " * 100),
        PageText(2, "Second page. " * 100),
    ]
    chunks = chunk_document(pages, size=300, overlap=30)
    assert {c.page for c in chunks} == {1, 2}
    assert all("Second" not in c.text for c in chunks if c.page == 1)
    assert all("First" not in c.text for c in chunks if c.page == 2)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
def test_overlap_starts_at_a_word_boundary():
    text = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_page(PageText(1, text), size=200, overlap=40)
    assert len(chunks) > 2
    for chunk in chunks[1:]:
        assert text[chunk.start_char - 1] == " "