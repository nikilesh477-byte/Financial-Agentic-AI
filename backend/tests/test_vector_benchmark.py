import numpy as np
import pytest

from backend.vectorstores.backends import BACKENDS
from backend.vectorstores.metrics import (
    precision_at_k,
    ranked_pages,
    recall_at_k,
    reciprocal_rank,
)


def test_ranked_pages_keeps_first_appearance_order():
    assert ranked_pages([40, 40, 12, 40, 7, 12]) == [40, 12, 7]


def test_recall_at_k_counts_relevant_pages_in_the_top_k():
    ranked = [40, 12, 7, 99]
    assert recall_at_k(ranked, {40, 7}, k=1) == 0.5
    assert recall_at_k(ranked, {40, 7}, k=3) == 1.0


def test_precision_at_k_uses_the_pages_returned():
    assert precision_at_k([40, 12, 7], {40, 7}, k=3) == pytest.approx(2 / 3)
    assert precision_at_k([], {40}, k=5) == 0.0


def test_reciprocal_rank_uses_the_first_relevant_page():
    assert reciprocal_rank([12, 7, 40], {40, 7}) == 0.5
    assert reciprocal_rank([12, 99], {40}) == 0.0


@pytest.mark.parametrize("backend_cls", BACKENDS, ids=lambda c: c.__name__)
def test_each_backend_returns_the_closest_vector_first(backend_cls):
    vectors = np.eye(4, dtype=np.float32)  # four mutually orthogonal unit vectors
    backend = backend_cls(vectors)
    query = np.array([0, 1, 0, 0], dtype=np.float32)
    hits = backend.search(query, k=2)
    assert len(hits) == 2
    assert hits[0] == 1