"""
core/retriever.py
──────────────────
Retrieves the most relevant document chunks for a given user query.

Process:
  1. The user's query is embedded using the same model as the documents.
  2. ChromaDB performs cosine similarity search against all stored vectors.
  3. The top-K most similar chunks are returned with their scores.

Why cosine similarity?
  It measures the angle between two vectors in embedding space.
  A score of 1.0 = identical meaning. 0.0 = unrelated. 
  It is scale-invariant — length of the vector does not matter, only direction.
"""

from typing import List, Tuple

from langchain.schema import Document
from langchain_chroma import Chroma

from config.settings import TOP_K_RESULTS


def retrieve_relevant_chunks(
    query: str,
    vector_store: Chroma,
    k: int = TOP_K_RESULTS,
) -> List[Tuple[Document, float]]:
    """
    Find the K most semantically similar document chunks for a query.

    Args:
        query:        The user's question or search string.
        vector_store: ChromaDB instance to search in.
        k:            Number of top results to return (default: TOP_K_RESULTS).

    Returns:
        List of (Document, similarity_score) tuples, sorted by relevance (highest first).
        similarity_score is between 0 and 1 — higher means more relevant.

    Note:
        ChromaDB returns distance scores (lower = more similar).
        We convert to similarity = 1 - distance for intuitive display.
    """
    if not query or not query.strip():
        return []

    # similarity_search_with_score returns (Document, distance) pairs
    # distance ≈ 0 means very similar; distance ≈ 2 means very different
    raw_results: List[Tuple[Document, float]] = vector_store.similarity_search_with_score(
        query.strip(),
        k=k,
    )

    # Convert distance → similarity for intuitive display (higher = better)
    results = []
    for doc, distance in raw_results:
        similarity = max(0.0, 1.0 - distance)   # clamp to [0, 1]
        results.append((doc, similarity))

    # Log retrieved chunks for debugging
    print(f"\n🔍 Query: '{query[:60]}{'...' if len(query) > 60 else ''}'")
    print(f"   Retrieved {len(results)} chunk(s):")
    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        print(f"   [{i+1}] score={score:.3f} | {source} p.{page} | "
              f"'{doc.page_content[:60].strip()}...'")

    return results
