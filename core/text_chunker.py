"""
core/text_chunker.py
─────────────────────
Splits large documents into smaller, overlapping chunks.

Why chunk?
  An entire 100-page PDF cannot be embedded as one vector — it loses all
  specificity. By splitting into focused ~500-character chunks, each piece
  represents a single idea and can be retrieved precisely.

Why overlap?
  Information at chunk boundaries would be lost without overlap. The 50-char
  overlap repeats the tail of each chunk at the start of the next, so no
  sentence is ever cut off with no context.
"""

from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split a list of Documents into smaller overlapping chunks.

    Uses RecursiveCharacterTextSplitter which tries to split on:
      1. Paragraph breaks  (\n\n)  ← preferred — keeps ideas together
      2. Line breaks       (\n)
      3. Sentence ends     (". ")
      4. Word boundaries   (" ")
      5. Characters              ← last resort

    Args:
        documents: List of LangChain Document objects.

    Returns:
        List of smaller Document chunks, each with inherited metadata
        (source, page) plus a "chunk_index" field.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,   # stores character position in metadata
    )

    chunks = splitter.split_documents(documents)

    # Add a sequential chunk index for easier debugging
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    print(
        f"[INFO] Created {len(chunks)} chunks from {len(documents)} page(s) "
        f"[size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}]"
    )
    return chunks
