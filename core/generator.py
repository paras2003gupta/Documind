"""
core/generator.py
──────────────────
Generates grounded answers using the Gemini LLM.

The generation process:
  1. Format the retrieved chunks into a readable context block.
  2. Build a full prompt: system instructions + context + history + question.
  3. Call the Gemini API and return the answer + source citations.

Key design decisions:
  - Temperature = 0.1  → low randomness, more factual answers
  - System prompt explicitly instructs the model to stay within context
  - Last 6 messages (3 turns) of history included for conversational flow
  - Sources extracted from metadata for citation display in the UI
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
# System Prompt — the instructions given to Gemini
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
        retrieved_chunks: List of (Document, similarity_score) tuples.

    Returns:
        A formatted string to be inserted into the prompt.
    """
    if not retrieved_chunks:
        return "No relevant context found in the uploaded documents."

    context_parts = []
    for i, (doc, score) in enumerate(retrieved_chunks):
        source = doc.metadata.get("source", "Unknown file")
        page = doc.metadata.get("page", "N/A")
        text = doc.page_content.strip()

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

    # Keep last max_turns * 2 messages (user + assistant each count as 1)
    recent = chat_history[-(max_turns * 2):]
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "DocuMind"
        lines.append(f"{role}: {msg['content']}")

    return "\n".join(lines)


def _extract_sources(retrieved_chunks: List[Tuple[Document, float]]) -> List[Dict[str, Any]]:
    """
    Extract structured source information for UI display.

    Args:
        retrieved_chunks: List of (Document, similarity_score) tuples.

    Returns:
        List of dicts with keys: file, page, relevance_score, preview.
    """
    sources = []
    seen = set()  # Deduplicate sources (same file+page)

    for doc, score in retrieved_chunks:
        source_file = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        key = f"{source_file}::{page}"

        if key not in seen:
            seen.add(key)
            sources.append({
                "file": source_file,
                "page": page,
                "relevance_score": round(score, 3),
                "preview": doc.page_content.strip()[:200] + "..."
                           if len(doc.page_content) > 200
                           else doc.page_content.strip(),
            })

    return sources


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
        retrieved_chunks: Top-K relevant document chunks from ChromaDB.
        chat_history:     Previous conversation messages for context.

    Returns:
        Dict with:
          "answer"  → str: The generated answer text.
          "sources" → list: Source citation metadata for UI display.
    """
    if chat_history is None:
        chat_history = []

    # Configure Gemini API
    genai.configure(api_key=get_api_key())

    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        generation_config=genai.GenerationConfig(
            temperature=LLM_TEMPERATURE,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ),
    )

    # Build all parts of the prompt
    context_block = _format_context(retrieved_chunks)
    history_block = _format_history(chat_history)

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

    # Call Gemini API
    try:
        response = model.generate_content(full_prompt)
        answer_text = response.text.strip()
    except Exception as e:
        answer_text = (
            f"⚠️ An error occurred while generating the answer: {str(e)}\n"
            "Please check your API key and internet connection."
        )

    sources = _extract_sources(retrieved_chunks)

    return {
        "answer": answer_text,
        "sources": sources,
    }
