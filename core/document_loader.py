"""
core/document_loader.py
───────────────────────
Loads PDF, DOCX, and TXT files into LangChain Document objects.

Each Document has:
  - page_content : the raw text of that page/section
  - metadata     : dict with "source" (filename) and "page" (page number)
"""

import os
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain.schema import Document


def load_document(file_path: str) -> List[Document]:
    """
    Load a single document and return a list of LangChain Document objects.

    Args:
        file_path: Absolute or relative path to the file.

    Returns:
        List of Document objects (one per page for PDFs, one for TXT/DOCX).

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif extension == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
    elif extension == ".docx":
        loader = Docx2txtLoader(str(file_path))
    else:
        raise ValueError(
            f"Unsupported file type: '{extension}'. "
            f"Supported types: .pdf, .txt, .docx"
        )

    documents = loader.load()

    # Ensure every document has a clean source name in metadata
    for doc in documents:
        doc.metadata["source"] = path.name  # just filename, not full path

    print(f"[INFO] Loaded {len(documents)} page(s) from '{path.name}'")
    return documents


def load_multiple_documents(file_paths: List[str]) -> List[Document]:
    """
    Load multiple documents and combine them into one list.

    Args:
        file_paths: List of file paths to load.

    Returns:
        Combined list of all Document objects from all files.
        Files that fail to load are skipped with an error message.
    """
    all_documents: List[Document] = []

    for file_path in file_paths:
        try:
            docs = load_document(file_path)
            all_documents.extend(docs)
        except Exception as e:
            print(f"❌ Error loading '{file_path}': {e}")

    print(f"[INFO] Total pages loaded: {len(all_documents)} from {len(file_paths)} file(s)")
    return all_documents
