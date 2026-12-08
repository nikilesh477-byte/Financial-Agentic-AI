"""Compare four ways of searching the same annual report vectors.

Every backend gets the same chunks, the same vectors, and the same questions.
Accuracy is scored per page. Speed is the median time of repeated searches, with
query embedding excluded because every backend shares it.

Run from the project root:
    python -m backend.vectorstores.benchmark
"""
from __future__ import annotations

import gc
import json
import logging
import statistics
import time
from dataclasses import asdict, dataclass

import matplotlib

matplotlib.use("Agg")  # save charts to files; never open windows
# The imports below must come after matplotlib.use("Agg").
import matplotlib.pyplot as plt
import psutil

from backend.financial_analysis.data_loader import PROJECT_ROOT
from backend.rag.embeddings import SentenceTransformerEmbedder, embed_query
from backend.rag.ingest import get_index
from backend.vectorstores.backends import BACKENDS, NumpyBackend
from backend.vectorstores.metrics import (
    precision_at_k,
    ranked_pages,
    recall_at_k,
    reciprocal_rank,
)
from backend.vectorstores.questions import QUESTIONS

logger = logging.getLogger(__name__)

RESULTS_DIR = PROJECT_ROOT / "docs"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
CANDIDATE_CHUNKS = 20  # chunks retrieved per question, then grouped into pages
TIMING_REPEATS = 30    # searches per question when measuring speed
TOP_K_AGREEMENT = 5    # top chunks compared with the exact baseline


@dataclass
class BackendResult:
    name: str
    build_seconds: float
    memory_mb: float
    median_latency_ms: float
    recall_at_1: float
    recall_at_5: float
    precision_at_5: float
    mrr: float
    agreement_with_exact: float


def _mean(rows: list[dict], key: str) -> float:
    return round(statistics.fmean(row[key] for row in rows), 4)


def measure_backend(backend_cls, vectors, questions, query_vectors, page_of,
                    reference) -> BackendResult:
    gc.collect()
    process = psutil.Process()
    rss_before = process.memory_info().rss
    start = time.perf_counter()
    backend = backend_cls(vectors)
    build_seconds = time.perf_counter() - start
    gc.collect()
    memory_mb = (process.memory_info().rss - rss_before) / 1024 ** 2

    accuracy_rows: list[dict] = []
    agreement: list[float] = []
    for q in questions:
        found = backend.search(query_vectors[q.qid], CANDIDATE_CHUNKS)
        ranked = ranked_pages([page_of[i] for i in found])
        relevant = set(q.relevant_pages)
        accuracy_rows.append({
            "recall_at_1": recall_at_k(ranked, relevant, 1),
            "recall_at_5": recall_at_k(ranked, relevant, 5),
            "precision_at_5": precision_at_k(ranked, relevant, 5),
            "mrr": reciprocal_rank(ranked, relevant),
        })
        exact_top = set(reference[q.qid][:TOP_K_AGREEMENT])
        agreement.append(len(set(found[:TOP_K_AGREEMENT]) & exact_top) / TOP_K_AGREEMENT)

    medians: list[float] = []
    for q in questions:
        timings = []
        for _ in range(TIMING_REPEATS):
            t0 = time.perf_counter()
            backend.search(query_vectors[q.qid], CANDIDATE_CHUNKS)
            timings.append((time.perf_counter() - t0) * 1000)
        medians.append(statistics.median(timings))

    return BackendResult(
        name=backend.name,
        build_seconds=round(build_seconds, 3),
        memory_mb=round(memory_mb, 1),
        median_latency_ms=round(statistics.fmean(medians), 3),
        recall_at_1=_mean(accuracy_rows, "recall_at_1"),
        recall_at_5=_mean(accuracy_rows, "recall_at_5"),
        precision_at_5=_mean(accuracy_rows, "precision_at_5"),
        mrr=_mean(accuracy_rows, "mrr"),
        agreement_with_exact=round(statistics.fmean(agreement), 4),
    )


def run_benchmark() -> list[BackendResult]:
    embedder = SentenceTransformerEmbedder()
    store = get_index(embedder)  # the Phase 5 index: same chunks and vectors for every backend
    questions = [q for q in QUESTIONS if q.relevant_pages]
    if not questions:
        raise ValueError("No questions have confirmed relevant pages")

    query_vectors = {q.qid: embed_query(embedder, q.question) for q in questions}
    page_of = [chunk.page for chunk in store.chunks]

    exact = NumpyBackend(store.vectors)
    reference = {q.qid: exact.search(query_vectors[q.qid], CANDIDATE_CHUNKS) for q in questions}

    results = []
    for backend_cls in BACKENDS:
        logger.info("Measuring %s", backend_cls.name)
        results.append(measure_backend(backend_cls, store.vectors, questions,
                                       query_vectors, page_of, reference))
    return results


def markdown_table(results: list[BackendResult]) -> str:
    header = ("| Backend | Build (s) | Memory (MB) | Median search (ms) | Recall@1 "
              "| Recall@5 | Precision@5 | MRR | Agreement with exact top-5 |")
    divider = "|" + "---|" * 9
    rows = [
        f"| {r.name} | {r.build_seconds} | {r.memory_mb} | {r.median_latency_ms} "
        f"| {r.recall_at_1} | {r.recall_at_5} | {r.precision_at_5} | {r.mrr} "
        f"| {r.agreement_with_exact} |"
        for r in results
    ]
    return "\n".join([header, divider, *rows])


def write_results(results: list[BackendResult], question_count: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "benchmark_results.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )
    notes = (
        f"Questions scored: {question_count}. Candidate chunks per question: {CANDIDATE_CHUNKS}. "
        f"Speed is the median of {TIMING_REPEATS} repeated searches per question, averaged over "
        "questions. Query embedding is excluded. Memory is the change in process memory while "
        "each index was built, so treat it as approximate.\n\n"
    )
    (RESULTS_DIR / "benchmark_results.md").write_text(
        "# Vector database benchmark\n\n" + notes + markdown_table(results) + "\n",
        encoding="utf-8",
    )


def plot_results(results: list[BackendResult]) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    names = [r.name for r in results]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(names, [r.median_latency_ms for r in results], color="#2a9d8f")
    ax.set_title("Median search time per question")
    ax.set_xlabel("milliseconds")
    fig.tight_layout()
    speed_path = FIGURES_DIR / "05_vector_db_speed.png"
    fig.savefig(speed_path, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.25
    positions = list(range(len(results)))
    series = [
        ("Recall@1", "recall_at_1", "#264653"),
        ("Recall@5", "recall_at_5", "#2a9d8f"),
        ("MRR", "mrr", "#e9c46a"),
    ]
    for offset, (label, attr, color) in enumerate(series):
        ax.bar([p + (offset - 1) * width for p in positions],
               [getattr(r, attr) for r in results], width, label=label, color=color)
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Page-level retrieval accuracy")
    ax.legend()
    fig.tight_layout()
    accuracy_path = FIGURES_DIR / "06_vector_db_accuracy.png"
    fig.savefig(accuracy_path, dpi=120)
    plt.close(fig)
    return [str(speed_path), str(accuracy_path)]


def main() -> None:
    logging.basicConfig(level="INFO", format="%(levelname)s | %(message)s")
    results = run_benchmark()
    question_count = len([q for q in QUESTIONS if q.relevant_pages])
    write_results(results, question_count)
    charts = plot_results(results)
    print(markdown_table(results))
    print(f"\nSaved: {RESULTS_DIR / 'benchmark_results.md'}")
    for path in charts:
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()