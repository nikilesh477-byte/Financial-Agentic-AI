"""Answer a question using only the passages retrieved from the report.

Flow:
  1. Retrieve the passages most similar to the question.
  2. Put them in a prompt and ask Gemini to answer from those passages alone.
  3. Check the citations: each cited page must have been retrieved, and every
     figure in a claim must appear as a whole number on the page the claim cites.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from backend.rag.chunking import Chunk
from backend.rag.embeddings import Embedder, embed_query
from backend.rag.vector_store import VectorStore

NOT_FOUND = "The report does not contain this information."
REFUSAL_MARKER = "does not contain this information"

SYSTEM_INSTRUCTION = f"""You answer questions about a company's annual report.

Rules:
1. Use only the numbered passages provided. Do not use outside knowledge.
2. After each claim, cite the page where that specific figure or fact appears in the passage text, in the form [PDF page N]. Do not cite a page just because it was retrieved.
3. Keep figures exactly as printed, including Indian digit grouping such as 2,52,753. Do not convert or round them.
4. If passages give different figures for the same thing (for example, company versus group), report each one and say what it refers to. If the same figure is described under two names, state it once and name both.
5. If the passages do not contain the answer, reply with exactly: {NOT_FOUND}
"""

_CITATION = re.compile(r"PDF page (\d+)")
_CITATION_BLOCK = re.compile(r"\[[^\[\]]*PDF page[^\[\]]*\]")
# Matches Indian (2,52,753) and western (352,095) digit grouping.
_FIGURE = re.compile(r"\d{1,3}(?:,\d{2,3})+")


@dataclass
class Source:
    chunk_id: str
    page: int
    score: float
    excerpt: str


@dataclass
class Answer:
    question: str
    answer: str
    found: bool
    sources: list[Source]
    cited_pages: list[int]
    unsupported_citations: list[int]
    unsupported_figures: list[dict] = field(default_factory=list)


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    blocks = [
        f"[Passage {i}, PDF page {chunk.page}]\n{chunk.text}"
        for i, (chunk, _) in enumerate(hits, start=1)
    ]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def extract_cited_pages(text: str) -> list[int]:
    """Page numbers written as [PDF page N] in the answer, sorted, without repeats."""
    return sorted({int(p) for p in _CITATION.findall(text)})


def appears_as_whole_number(figure: str, text: str) -> bool:
    """True only if the figure stands alone, so 3,28,594 does not match inside 13,28,594."""
    pattern = rf"(?<!\d)(?<!\d,){re.escape(figure)}(?!\d)(?!,\d)"
    return re.search(pattern, text) is not None


def find_unsupported_figures(answer: str, chunks: list[Chunk]) -> list[dict]:
    """Find figures that do not appear on the page the claim cites.

    The answer is split at each citation. Each figure in the text before a citation
    must appear on the cited page as a whole number. The check uses every chunk of
    that page, not only the ones that were retrieved.
    """
    problems: list[dict] = []
    position = 0
    for block in _CITATION_BLOCK.finditer(answer):
        claim = answer[position:block.start()]
        position = block.end()
        pages = extract_cited_pages(block.group(0))
        figures = set(_FIGURE.findall(claim))
        if not pages or not figures:
            continue
        page_text = " ".join(c.text for c in chunks if c.page in pages)
        missing = sorted(f for f in figures if not appears_as_whole_number(f, page_text))
        if missing:
            problems.append({"figures": missing, "cited_pages": pages})
    return problems


def answer_question(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    generate: Callable[[str, str], str],
    k: int = 5,
) -> Answer:
    hits = store.search(embed_query(embedder, question), k=k)
    if not hits:
        return Answer(question, NOT_FOUND, found=False, sources=[],
                      cited_pages=[], unsupported_citations=[])

    text = generate(build_prompt(question, hits), SYSTEM_INSTRUCTION).strip()
    retrieved_pages = {chunk.page for chunk, _ in hits}
    cited = extract_cited_pages(text)

    sources = [
        Source(
            chunk_id=chunk.chunk_id,
            page=chunk.page,
            score=round(score, 3),
            excerpt=" ".join(chunk.text.split())[:200],
        )
        for chunk, score in hits
    ]
    return Answer(
        question=question,
        answer=text,
        found=REFUSAL_MARKER not in text.lower(),
        sources=sources,
        cited_pages=cited,
        unsupported_citations=[p for p in cited if p not in retrieved_pages],
        unsupported_figures=find_unsupported_figures(text, store.chunks),
    )