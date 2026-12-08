"""Benchmark questions for comparing vector databases on the annual report.

Ground truth comes from two steps:
  1. Keyword matching: a page is a candidate when every keyword group appears on it.
  2. Human check: you confirm the candidate pages in the PDF, and they go into
     relevant_pages. The benchmark uses only confirmed pages.

Run from the project root to list the candidate pages for each question:
    python -m backend.vectorstores.questions
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from pypdf import PdfReader

from backend.rag.pdf_loader import DEFAULT_PDF


@dataclass
class BenchmarkQuestion:
    qid: str
    question: str
    keyword_groups: list[list[str]]
    relevant_pages: list[int] = field(default_factory=list)  # filled after the manual check


QUESTIONS: list[BenchmarkQuestion] = [
    BenchmarkQuestion("q01", "How many employees does the company have on a standalone basis?",
                      [["2,52,753"]], relevant_pages=[40]),
    BenchmarkQuestion("q02", "How many employees did the group have on a consolidated basis?",
                      [["3,28,594"]], relevant_pages=[10, 25, 40, 84]),
    BenchmarkQuestion("q03", "How many other-than-permanent employees were there in fiscal 2026?",
                      [["23,501"]], relevant_pages=[143, 167]),
    BenchmarkQuestion("q04", "What grievance mechanism is available to employees?",
                      [["resolution hub"]], relevant_pages=[39, 82, 159]),
    BenchmarkQuestion("q05", "What types of customers does the company serve?",
                      [["types of customers"]], relevant_pages=[143]),
    BenchmarkQuestion("q06", "What was the average training hours per employee in fiscal 2026?",
                      [["average training hours"]], relevant_pages=[25, 159]),
    BenchmarkQuestion("q07", "What mechanism does the Whistleblower Policy establish?",
                      [["vigil mechanism"]], relevant_pages=[73]),
    BenchmarkQuestion("q08", "What acronym encapsulates the company's values?",
                      [["C-LIFE"]], relevant_pages=[10]),
    BenchmarkQuestion("q09", "According to the Human Rights Statement, how should people treat each other?",
                      [["Human Rights Statement"], ["Dignity"]], relevant_pages=[84]),
    BenchmarkQuestion("q10", "What is the company's policy on sexual harassment?",
                      [["sexual harassment"]], relevant_pages=[39, 83]),
    BenchmarkQuestion("q11", "What total dividend per share did the company announce for fiscal 2026?",
                      [["dividend per share"]], relevant_pages=[18, 38]),    
    BenchmarkQuestion("q12", "How many committees did the Board have as on March 31, 2026?",
                      [["six committees"]], relevant_pages=[42]),
    BenchmarkQuestion("q14", "Where are the research and development particulars disclosed?",
                      [["research and development"]], relevant_pages=[44]),
    BenchmarkQuestion("q15", "Which committee reviewed the company's information security and data privacy policies?",
                      [["data privacy policies"]], relevant_pages=[109]),
    BenchmarkQuestion("q16", "What was voluntary attrition for IT services?",
                      [["Voluntary attrition for IT services"]], relevant_pages=[144]),
    BenchmarkQuestion("q17", "What carbon neutrality commitment has the company made?",
                      [["carbon neutral"]], relevant_pages=[9, 16]),
    BenchmarkQuestion("q18", "How many differently-abled employees are there?",
                      [["differently-abled"]], relevant_pages=[143]),
       BenchmarkQuestion("q20", "What was consolidated revenue from operations in fiscal 2026?",
                      [["1,78,650"]], relevant_pages=[10, 33]),
]

def _pattern(keyword: str) -> re.Pattern[str]:
    """Match the keyword even when the PDF text has stray spaces or line breaks inside it,
    such as '2, 52,753' or 'Resolution' followed by a line break and 'Hub'."""
    parts = [re.escape(ch) for ch in keyword if not ch.isspace()]
    return re.compile(r"\s*".join(parts), re.IGNORECASE)


def find_candidate_pages(page_texts: dict[int, str],
                         keyword_groups: list[list[str]]) -> list[int]:
    """Pages where every keyword group has at least one keyword present."""
    if not keyword_groups or not all(keyword_groups):
        raise ValueError("keyword_groups must contain at least one keyword per group")
    matches = []
    for page in sorted(page_texts):
        text = page_texts[page]
        if all(any(_pattern(k).search(text) for k in group) for group in keyword_groups):
            matches.append(page)
    return matches


def snippet(text: str, keyword: str, width: int = 90) -> str:
    """A short piece of the page around the first match, for quick checking."""
    match = _pattern(keyword).search(text)
    if match is None:
        return ""
    start = max(0, match.start() - width)
    end = min(len(text), match.end() + width)
    return " ".join(text[start:end].split())


def load_page_texts(path=DEFAULT_PDF) -> dict[int, str]:
    reader = PdfReader(str(path))
    return {number: (page.extract_text() or "")
            for number, page in enumerate(reader.pages, start=1)}


def main() -> None:
    page_texts = load_page_texts()
    print(f"Loaded {len(page_texts)} pages. Candidate pages per question:\n")
    for q in QUESTIONS:
        pages = find_candidate_pages(page_texts, q.keyword_groups)
        shown = ", ".join(str(p) for p in pages[:15]) + (" ..." if len(pages) > 15 else "")
        print(f"{q.qid}  {q.question}")
        print(f"     candidates ({len(pages)}): {shown or 'none'}")
        for page in pages[:2]:
            print(f"     p{page}: {snippet(page_texts[page], q.keyword_groups[0][0])}")
        print()


if __name__ == "__main__":
    main()