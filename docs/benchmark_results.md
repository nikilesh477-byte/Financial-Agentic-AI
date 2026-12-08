# Vector database benchmark

Questions scored: 18. Candidate chunks per question: 20. Speed is the median of 30 repeated searches per question, averaged over questions. Query embedding is excluded. Memory is the change in process memory while each index was built, so treat it as approximate.

| Backend | Build (s) | Memory (MB) | Median search (ms) | Recall@1 | Recall@5 | Precision@5 | MRR | Agreement with exact top-5 |
|---|---|---|---|---|---|---|---|---|
| numpy (exact) | 0.0 | 0.0 | 0.228 | 0.4491 | 0.6389 | 0.1889 | 0.706 | 1.0 |
| FAISS (exact) | 0.002 | 2.5 | 0.112 | 0.4491 | 0.6389 | 0.1889 | 0.706 | 1.0 |
| ChromaDB (approximate) | 0.466 | 33.9 | 1.083 | 0.4491 | 0.6389 | 0.1889 | 0.706 | 1.0 |
| Qdrant (approximate) | 0.25 | 24.1 | 7.747 | 0.4491 | 0.6389 | 0.1889 | 0.706 | 1.0 |
