"""Ranking metrics for page-level retrieval.

A page counts as found when any of its chunks is retrieved. Pages are ranked in
the order their first chunk appears in the results.
"""
from __future__ import annotations


def ranked_pages(chunk_pages: list[int]) -> list[int]:
    """Unique pages, in the order they first appear."""
    return list(dict.fromkeys(chunk_pages))


def recall_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """Share of the correct pages that appear in the top k pages."""
    if not relevant:
        raise ValueError("relevant must not be empty")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list[int], relevant: set[int], k: int) -> float:
    """Share of the top k returned pages that are correct."""
    top = ranked[:k]
    if not top:
        return 0.0
    return len(set(top) & relevant) / len(top)


def reciprocal_rank(ranked: list[int], relevant: set[int]) -> float:
    """1 divided by the position of the first correct page. 0 if none is found."""
    for position, page in enumerate(ranked, start=1):
        if page in relevant:
            return 1.0 / position
    return 0.0