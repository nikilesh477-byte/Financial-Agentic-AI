import numpy as np
import pytest

from backend.rag.chunking import Chunk
from backend.rag.embeddings import QUERY_PREFIX, embed_passages, embed_query
from backend.rag.vector_store import VectorStore

VOCAB = {"revenue": 0, "profit": 1, "cash": 2, "employees": 3}


class FakeEmbedder:
    """Stand-in for the real model. Counts known words, so tests run without the download."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.seen.extend(texts)
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                key = word.strip(".,:?")
                if key in VOCAB:
                    out[row, VOCAB[key]] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def make_chunk(page: int, text: str) -> Chunk:
    return Chunk(chunk_id=f"p{page}-c0", page=page, text=text, start_char=0)


def test_search_puts_the_most_similar_chunk_first():
    chunks = [
        make_chunk(1, "cash cash"),
        make_chunk(2, "revenue revenue revenue"),
        make_chunk(3, "profit"),
    ]
    store = VectorStore(chunks, FakeEmbedder().encode([c.text for c in chunks]))
    query = FakeEmbedder().encode(["revenue"])[0]

    hits = store.search(query, k=2)
    assert len(hits) == 2
    assert hits[0][0].page == 2
    assert hits[0][1] == pytest.approx(1.0)


def test_empty_store_returns_no_hits():
    store = VectorStore([], np.empty((0, 4), dtype=np.float32))
    assert store.search(np.ones(4, dtype=np.float32)) == []


def test_chunk_and_vector_counts_must_match():
    with pytest.raises(ValueError, match="must match"):
        VectorStore([make_chunk(1, "cash")], np.zeros((2, 4), dtype=np.float32))


def test_save_and_load_round_trip(tmp_path):
    chunks = [make_chunk(1, "revenue growth"), make_chunk(2, "cash flow")]
    vectors = embed_passages(FakeEmbedder(), [c.text for c in chunks])
    store = VectorStore(chunks, vectors)

    store.save(tmp_path / "index")
    loaded = VectorStore.load(tmp_path / "index")

    assert loaded.chunks == chunks
    assert np.allclose(loaded.vectors, vectors)


def test_questions_get_the_query_prefix_but_passages_do_not():
    fake = FakeEmbedder()
    embed_passages(fake, ["revenue"])
    embed_query(fake, "revenue?")
    assert fake.seen[0] == "revenue"
    assert fake.seen[1] == QUERY_PREFIX + "revenue?"