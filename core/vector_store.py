"""
core/vector_store.py
─────────────────────
Handles all ChromaDB operations:
  - Loading the embedding model (runs locally, no API cost)
  - Creating a new vector store from chunks
  - Loading an existing vector store from disk
  - Adding new documents to an existing store
  - Deleting a collection (useful for resets)

Embedding model: all-MiniLM-L6-v2
  - 384-dimensional vectors
  - ~90 MB download (cached after first use)
  - Great quality/speed tradeoff for RAG systems
"""

import os
from typing import List

from langchain.schema import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config.settings import (
    EMBEDDING_MODEL,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
)


# ──────────────────────────────────────────────
# Embedding Model (cached at module level)
# ──────────────────────────────────────────────

_embedding_model: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load and cache the sentence-transformer embedding model.

    The model is loaded only once per process (module-level singleton).
    Runs entirely on CPU — no GPU or API key required.

    Returns:
        HuggingFaceEmbeddings instance ready for use.
    """
    global _embedding_model
    if _embedding_model is None:
        print(f"[INFO] Loading embedding model '{EMBEDDING_MODEL}' (one-time download ~90 MB)...")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},         # change to "cuda" if GPU available
            encode_kwargs={"normalize_embeddings": True},  # normalizes for cosine similarity
        )
        print("[INFO] Embedding model loaded.")
    return _embedding_model


# ──────────────────────────────────────────────
# Vector Store Operations
# ──────────────────────────────────────────────

def create_vector_store(chunks: List[Document]) -> Chroma:
    """
    Embed all chunks and persist them in ChromaDB.

    Creates a new collection (or overwrites if it already exists).
    Data is saved to disk at CHROMA_DB_PATH.

    Args:
        chunks: List of Document chunks to embed and store.

    Returns:
        Chroma vector store instance.
    """
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    embedding_model = get_embedding_model()

    # Delete existing collection if present (clean start)
    _delete_existing_collection()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=CHROMA_DB_PATH,
        collection_name=COLLECTION_NAME,
    )

    print(f"[INFO] Vector store created - {len(chunks)} chunks stored in '{CHROMA_DB_PATH}'")
    return vector_store


def load_vector_store() -> Chroma | None:
    """
    Load an existing ChromaDB vector store from disk.

    Returns:
        Chroma instance if the DB exists and has data, otherwise None.
    """
    if not os.path.exists(CHROMA_DB_PATH):
        return None

    embedding_model = get_embedding_model()

    try:
        vector_store = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embedding_model,
            collection_name=COLLECTION_NAME,
        )
        count = vector_store._collection.count()
        if count == 0:
            return None
        print(f"[INFO] Loaded existing vector store - {count} chunks found")
        return vector_store
    except Exception as e:
        print(f"⚠️  Could not load existing vector store: {e}")
        return None


def add_documents_to_store(chunks: List[Document], vector_store: Chroma) -> None:
    """
    Add new document chunks to an existing vector store.

    Useful for incrementally adding documents without re-processing everything.

    Args:
        chunks: New chunks to add.
        vector_store: Existing Chroma instance to add to.
    """
    vector_store.add_documents(chunks)
    print(f"[INFO] Added {len(chunks)} new chunks to the existing vector store")


def get_collection_stats(vector_store: Chroma) -> dict:
    """
    Return basic statistics about the current vector store.

    Args:
        vector_store: Chroma instance to inspect.

    Returns:
        Dict with 'total_chunks' and 'collection_name'.
    """
    count = vector_store._collection.count()
    return {
        "total_chunks": count,
        "collection_name": COLLECTION_NAME,
        "db_path": CHROMA_DB_PATH,
    }


def get_all_documents(vector_store: Chroma) -> List[Document]:
    """
    Retrieve all documents (chunks) stored in the vector database.
    """
    try:
        data = vector_store.get()
        documents = []
        if data and "documents" in data and "metadatas" in data:
            for text, metadata in zip(data["documents"], data["metadatas"]):
                documents.append(Document(page_content=text, metadata=metadata))
        return documents
    except Exception as e:
        print(f"[ERROR] Retrieving documents from store failed: {e}")
        return []


# ──────────────────────────────────────────────
# Internal Helpers
# ──────────────────────────────────────────────

def _delete_existing_collection() -> None:
    """
    Delete an existing ChromaDB collection to allow a clean re-index.
    Called internally before creating a new vector store.
    """
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        client.delete_collection(COLLECTION_NAME)
        print(f"[INFO] Cleared existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass  # Collection did not exist — that is fine

