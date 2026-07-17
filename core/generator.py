"""
core/generator.py
──────────────────
Generates grounded answers using the Gemini LLM.

Confidence Scoring:
  Computed mathematically from the hybrid retrieval scores (no LLM involved).
  Each retrieved chunk has a hybrid_score = 0.60 * semantic + 0.40 * BM25,
  where semantic = 1 - (L2_distance² / 2)  [correct cosine similarity formula
  for ChromaDB L2 distances on normalised unit vectors].

  Overall confidence = weighted average:
    top chunk  → 40% weight  (strongest signal)
    rest avg   → 60% weight  (breadth of coverage)

  The confidence value is stored internally and passed through the pipeline
  but is NOT rendered in the UI — it is available for logging/debugging.
"""

from pathlib import Path
from typing import List, Tuple, Dict, Any

import google.generativeai as genai
from langchain.schema import Document

from config.settings import (
    LLM_MODEL,
    LLM_TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    get_api_key,
)


# ──────────────────────────────────────────────
# System Prompt
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are DocuMind, an intelligent and helpful document assistant.
Your entire job is to answer questions based ONLY on the document context provided below.

STRICT RULES:
1. Answer ONLY using information from the provided context. Do not use any outside knowledge.
2. If the answer is not present in the context, respond with:
   "I couldn't find information about this in the uploaded documents."
3. Be concise, clear, and accurate.
4. When possible, mention which source or page the information comes from.
5. If the question is ambiguous, ask a clarifying question before answering.
6. Do NOT make up statistics, dates, names, or any facts not in the context.
7. You may quote directly from the context when it helps clarity.
"""


# ──────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────

def _format_context(retrieved_chunks: List[Tuple[Document, float]]) -> str:
    """
    Format retrieved chunks into a structured context block for the prompt.

    Each chunk is labeled with its source file, page, and relevance score
    so the LLM knows where information comes from.

    Args:
        retrieved_chunks: List of (Document, hybrid_score) tuples.

    Returns:
        A formatted string to be inserted into the prompt.
    """
    if not retrieved_chunks:
        return "No relevant context found in the uploaded documents."

    context_parts = []
    for i, (doc, score) in enumerate(retrieved_chunks):
        source = doc.metadata.get("source", "Unknown file")
        page   = doc.metadata.get("page", "N/A")
        text   = doc.page_content.strip()
        context_parts.append(
            f"[Source {i+1}: {source} | Page: {page} | Relevance: {score:.0%}]\n{text}"
        )

    return "\n\n" + "\n\n---\n\n".join(context_parts) + "\n"


def _format_history(chat_history: List[Dict[str, str]], max_turns: int = 3) -> str:
    """
    Format the recent conversation history for the prompt.

    We include the last `max_turns` full exchanges (user + assistant messages)
    so the LLM can resolve follow-up questions and references like "it", "that".

    Args:
        chat_history: List of {"role": "user"/"assistant", "content": str} dicts.
        max_turns: Maximum number of back-and-forth turns to include.

    Returns:
        Formatted history string, or empty string if no history.
    """
    if not chat_history:
        return ""

    recent = chat_history[-(max_turns * 2):]
    lines  = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "DocuMind"
        lines.append(f"{role}: {msg['content']}")

    return "\n".join(lines)


def _extract_sources(retrieved_chunks: List[Tuple[Document, float]]) -> List[Dict[str, Any]]:
    """
    Extract structured source information for UI display.

    Args:
        retrieved_chunks: List of (Document, hybrid_score) tuples.

    Returns:
        List of dicts with keys: file, page, relevance_score, preview.
    """
    sources = []
    seen    = set()   # deduplicate same file+page

    for doc, score in retrieved_chunks:
        source_file = doc.metadata.get("source", "Unknown")
        page        = doc.metadata.get("page", "N/A")
        key         = f"{source_file}::{page}"

        if key not in seen:
            seen.add(key)
            sources.append({
                "file":            source_file,
                "page":            page,
                "relevance_score": round(score, 3),
                "preview":         (
                    doc.page_content.strip()[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content.strip()
                ),
            })

    return sources


def _compute_confidence(retrieved_chunks: List[Tuple[Document, float]]) -> float:
    """
    Compute a retrieval-quality confidence score using pure mathematics.
    No LLM involved — based entirely on hybrid scores from the retriever.

    Formula:
      hybrid_score = 0.60 * cosine_similarity + 0.40 * bm25_score
      cosine_similarity = 1 - (L2_distance² / 2)   ← correct for ChromaDB
                                                        L2 on unit vectors

      confidence = 0.40 * top_score + 0.60 * mean(rest_scores)

    The top chunk gets higher weight (40%) because it is the primary source
    of the answer. The remaining chunks (60% weight as a group average)
    measure how broadly the context supports the query.

    Score range: 0.0 – 1.0
    This value is stored internally for logging/debugging but not shown in UI.

    Args:
        retrieved_chunks: List of (Document, hybrid_score) tuples,
                          sorted highest score first.

    Returns:
        Float confidence in [0.0, 1.0].
    """
    if not retrieved_chunks:
        return 0.0

    scores = [score for _, score in retrieved_chunks]

    if len(scores) == 1:
        return round(min(scores[0], 1.0), 3)

    top_score = scores[0]
    rest_avg  = sum(scores[1:]) / len(scores[1:])

    confidence = 0.40 * top_score + 0.60 * rest_avg
    return round(min(confidence, 1.0), 3)


# ──────────────────────────────────────────────
# Main Generation Function
# ──────────────────────────────────────────────

def generate_answer(
    query: str,
    retrieved_chunks: List[Tuple[Document, float]],
    chat_history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    """
    Generate a grounded answer using Gemini LLM.

    Args:
        query:            The user's current question.
        retrieved_chunks: Top-K relevant chunks from the hybrid retriever.
        chat_history:     Previous conversation messages for multi-turn context.

    Returns:
        Dict with:
          "answer"     → str:   The generated answer text.
          "sources"    → list:  Source citation metadata for UI display.
          "confidence" → float: Math-based retrieval quality score (0.0–1.0).
                                Stored internally; not rendered in the UI.
    """
    if chat_history is None:
        chat_history = []

    genai.configure(api_key=get_api_key())

    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        generation_config=genai.GenerationConfig(
            temperature=LLM_TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ),
    )

    context_block  = _format_context(retrieved_chunks)
    history_block  = _format_history(chat_history)

    history_section = (
        f"\n=== CONVERSATION HISTORY ===\n{history_block}\n"
        if history_block else ""
    )

    full_prompt = (
        f"{SYSTEM_PROMPT}\n"
        f"\n=== DOCUMENT CONTEXT ===\n{context_block}\n"
        f"{history_section}"
        f"\n=== CURRENT QUESTION ===\n{query}\n"
        f"\n=== YOUR ANSWER ===\n"
    )

    try:
        response    = model.generate_content(full_prompt)
        answer_text = response.text.strip()
    except Exception as e:
        answer_text = (
            f"⚠️ An error occurred while generating the answer: {str(e)}\n"
            "Please check your API key and internet connection."
        )

    sources    = _extract_sources(retrieved_chunks)
    confidence = _compute_confidence(retrieved_chunks)

    # Log confidence for debugging (not shown in UI)
    print(f"[CONFIDENCE] query='{query[:50]}' score={confidence:.3f}")

    return {
        "answer":     answer_text,
        "sources":    sources,
        "confidence": confidence,   # stored, not rendered
    }
