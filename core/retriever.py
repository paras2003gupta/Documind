"""
core/retriever.py
──────────────────
Retrieves the most relevant document chunks using Hybrid Search:
  - Semantic Search: ChromaDB cosine similarity (meaning-based)
  - BM25 Keyword Search: Traditional TF-IDF-style keyword matching
  - Fusion: Weighted combination of both scores (configurable in settings.py)

Why Hybrid?
  Semantic search is great for paraphrased questions ("what's the cost?" →
  matches "pricing is $50") but weak on exact keyword matches (IDs, names, codes).
  BM25 is the opposite — exact keywords work well, but paraphrases fail.
  Combining both covers each other's blind spots, which is what production
  RAG systems (Notion, Elastic, Cohere) actually use.
"""

from typing import List, Tuple
from collections import defaultdict

from langchain.schema import Document
from langchain_chroma import Chroma

from config.settings import TOP_K_RESULTS, BM25_WEIGHT, SEMANTIC_WEIGHT


# ──────────────────────────────────────────────
# BM25 Helpers
# ──────────────────────────────────────────────

def _build_bm25_index(docs: List[Document]):
    """
    Build a BM25 index over a list of Documents.
    Returns the BM25 object and the tokenized corpus.
    """
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [
        doc.page_content.lower().split() for doc in docs
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


def _bm25_scores(query: str, docs: List[Document]) -> List[float]:
    """
    Compute normalised BM25 scores (0–1) for each document in the list.

    Returns a list of floats, same length as docs.
    0.0 = no keyword match, 1.0 = highest-scoring document.
    """
    if not docs:
        return []

    bm25, _ = _build_bm25_index(docs)
    tokenized_query = query.lower().split()
    raw_scores = bm25.get_scores(tokenized_query)

    max_score = max(raw_scores) if max(raw_scores) > 0 else 1.0
    normalised = [float(s) / max_score for s in raw_scores]
    return normalised


# ──────────────────────────────────────────────
# Main Hybrid Retrieval Function
# ──────────────────────────────────────────────

def retrieve_relevant_chunks(
    query: str,
    vector_store: Chroma,
    k: int = TOP_K_RESULTS,
) -> List[Tuple[Document, float]]:
    """
    Hybrid retrieval: BM25 keyword search + Semantic vector search, fused by
    a weighted average.

    Strategy:
      1. Pull a larger candidate pool (k * 3) from ChromaDB semantic search.
      2. Score the same candidates with BM25 using the raw query.
      3. Fuse: hybrid_score = SEMANTIC_WEIGHT * sem + BM25_WEIGHT * bm25
      4. Re-rank and return the top-k by hybrid score.

    Args:
        query:        The user's question.
        vector_store: ChromaDB Chroma instance.
        k:            Number of results to return.

    Returns:
        List of (Document, hybrid_score) tuples, highest score first.
        hybrid_score is between 0 and 1.
    """
    if not query or not query.strip():
        return []

    # Step 1 — Semantic search: fetch a wider candidate pool.
    # Cap at k*2 (not k*3) so we don’t request more than a small resume/doc
    # typically holds, which caused ChromaDB to silently reduce n_results and
    # distort score normalisation.
    candidate_k = min(k * 2, 15)
    raw_results: List[Tuple[Document, float]] = (
        vector_store.similarity_search_with_score(query.strip(), k=candidate_k)
    )

    if not raw_results:
        return []

    # Convert ChromaDB L2 distance → cosine similarity (higher = better).
    # ChromaDB uses L2 distance on normalized vectors, which ranges 0–2.
    # Correct formula: cosine_similarity = 1 - (L2_distance² / 2)
    # Using plain (1 - distance) undershoots badly — a good match at
    # distance=0.84 would falsely score 16% instead of the correct ~65%.
    docs: List[Document] = []
    sem_scores: List[float] = []
    for doc, distance in raw_results:
        docs.append(doc)
        sem_scores.append(max(0.0, 1.0 - (distance ** 2) / 2))

    # Step 2 — BM25 scores over the same candidate pool
    bm25_scores_list = _bm25_scores(query, docs)

    # Step 3 — Weighted fusion
    fused: List[Tuple[Document, float]] = []
    for doc, sem, bm25 in zip(docs, sem_scores, bm25_scores_list):
        hybrid = SEMANTIC_WEIGHT * sem + BM25_WEIGHT * bm25
        fused.append((doc, round(hybrid, 4)))

    # Step 4 — Re-rank and return top-k
    fused.sort(key=lambda x: x[1], reverse=True)
    results = fused[:k]

    # Debug log
    print(f"\n[HYBRID QUERY] '{query[:60]}{'...' if len(query) > 60 else ''}'")
    print(f"   Candidates: {len(docs)} | Returning top-{k}")
    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        print(f"   [{i+1}] hybrid={score:.3f} | {source} p.{page} | "
              f"'{doc.page_content[:60].strip()}...'")

    return results
