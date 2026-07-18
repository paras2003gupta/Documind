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
        documents = loader.load()
    elif extension == ".txt":
        # Robust text loading with fallback encoding to prevent crash on CP1252/Latin-1
        try:
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents = loader.load()
        except UnicodeDecodeError:
            loader = TextLoader(str(file_path), encoding="latin-1")
            documents = loader.load()
    elif extension == ".docx":
        # Native docx parsing using python-docx (table support + no docx2txt import error)
        import docx
        doc = docx.Document(str(file_path))
        elements = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                elements.append(paragraph.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    elements.append(" | ".join(row_text))
        text = "\n".join(elements)
        documents = [Document(page_content=text, metadata={"source": path.name, "page": 1})]
    else:
        raise ValueError(
            f"Unsupported file type: '{extension}'. "
            f"Supported types: .pdf, .txt, .docx"
        )

    # Ensure every document has a clean source name and page number in metadata
    for doc in documents:
        doc.metadata["source"] = path.name  # just filename, not full path
        if "page" not in doc.metadata:
            doc.metadata["page"] = 1

    print(f"[INFO] Loaded {len(documents)} page(s) / sections from '{path.name}'")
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
