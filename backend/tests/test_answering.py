import numpy as np

from backend.rag.answer import (
    NOT_FOUND,
    SYSTEM_INSTRUCTION,
    answer_question,
    build_prompt,
    extract_cited_pages,
)
from backend.rag.chunking import Chunk
from backend.rag.vector_store import VectorStore

VOCAB = {"revenue": 0, "employees": 1}


class FakeEmbedder:
    def encode(self, texts):
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                key = word.strip(".,:?")
                if key in VOCAB:
                    out[row, VOCAB[key]] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def make_store():
    chunks = [
        Chunk("p10-c0", 10, "Revenue was strong this year.", 0),
        Chunk("p40-c0", 40, "The Company had 2,52,753 employees.", 0),
        Chunk("p90-c0", 90, "Office locations are listed here.", 0),
    ]
    fake = FakeEmbedder()
    return VectorStore(chunks, fake.encode([c.text for c in chunks])), fake


def test_prompt_labels_each_passage_with_its_page():
    store, fake = make_store()
    hits = store.search(fake.encode(["employees"])[0], k=1)
    prompt = build_prompt("How many employees?", hits)
    assert "PDF page 40" in prompt
    assert "2,52,753" in prompt
    assert prompt.endswith("Question: How many employees?")


def test_answer_sends_top_passages_and_instructions_to_the_model():
    store, fake = make_store()
    seen = {}

    def fake_llm(prompt, system):
        seen["prompt"] = prompt
        seen["system"] = system
        return "The company had 2,52,753 employees [PDF page 40]."

    result = answer_question("How many employees?", store, fake, fake_llm, k=1)
    assert "2,52,753" in seen["prompt"]
    assert seen["system"] == SYSTEM_INSTRUCTION
    assert result.found is True
    assert result.cited_pages == [40]
    assert result.unsupported_citations == []
    assert result.sources[0].page == 40


def test_citation_to_a_page_not_retrieved_is_flagged():
    store, fake = make_store()

    def fake_llm(prompt, system):
        return "Revenue was strong [PDF page 10]. Employees: 2,52,753 [PDF page 40]."

    result = answer_question("How many employees?", store, fake, fake_llm, k=1)
    assert result.cited_pages == [10, 40]
    assert result.unsupported_citations == [10]


def test_model_refusal_is_marked_as_not_found():
    store, fake = make_store()
    result = answer_question("What is the CEO's pet's name?", store, fake,
                             lambda prompt, system: NOT_FOUND, k=2)
    assert result.found is False


def test_empty_store_never_calls_the_model():
    empty = VectorStore([], np.empty((0, len(VOCAB)), dtype=np.float32))

    def must_not_be_called(prompt, system):
        raise AssertionError("the model should not be called")

    result = answer_question("anything", empty, FakeEmbedder(), must_not_be_called)
    assert result.found is False
    assert result.answer == NOT_FOUND


def test_extract_cited_pages_reads_every_citation():
    text = "First point [PDF page 12] and another [PDF page 3, PDF page 12]."
    assert extract_cited_pages(text) == [3, 12]


def test_figure_on_the_cited_page_passes_the_check():
    store, fake = make_store()
    result = answer_question(
        "How many employees?", store, fake,
        lambda prompt, system: "The Company had 2,52,753 employees [PDF page 40].",
        k=1,
    )
    assert result.unsupported_figures == []


def test_figure_cited_to_the_wrong_page_is_flagged():
    store, fake = make_store()
    result = answer_question(
        "How many employees?", store, fake,
        lambda prompt, system: "Employees were 3,28,594 [PDF page 40].",
        k=1,
    )
    assert result.unsupported_figures == [{"figures": ["3,28,594"], "cited_pages": [40]}]


def test_figure_inside_a_longer_number_does_not_count():
    chunks = [Chunk("p40-c0", 40, "Group revenue was 13,28,594 crore.", 0)]
    fake = FakeEmbedder()
    store = VectorStore(chunks, fake.encode([c.text for c in chunks]))
    result = answer_question(
        "What was it?", store, fake,
        lambda prompt, system: "The figure was 3,28,594 [PDF page 40].",
        k=1,
    )
    assert result.unsupported_figures == [{"figures": ["3,28,594"], "cited_pages": [40]}]