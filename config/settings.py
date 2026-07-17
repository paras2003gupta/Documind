"""
config/settings.py
──────────────────
Central configuration for the DocuMind RAG system.
All tunable parameters are defined here in one place.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def get_api_key() -> str:
    """
    Load the Gemini API key.
    Priority:
      1. Environment variable / .env file (local dev)
      2. Streamlit secrets (Streamlit Cloud deployment)
    """
    # First try .env / environment variable (local development)
    key = os.getenv("GOOGLE_API_KEY", "")
    if key:
        return key

    # Fallback: Streamlit Cloud secrets
    try:
        import streamlit as st
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass

    raise ValueError(
        "GOOGLE_API_KEY not found.\n"
        "Create a .env file in the project root with:\n"
        "  GOOGLE_API_KEY=your_key_here\n"
        "Get a free key at: https://aistudio.google.com/app/apikey"
    )


# ──────────────────────────────────────────────
# LLM Configuration
# ──────────────────────────────────────────────
# Model can be overridden via .env: LLM_MODEL=gemini-2.0-flash-lite
# Free tier models:
#   gemini-flash-lite-latest  → active free tier on this key/project
#   gemini-flash-latest       → active free tier on this key/project
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-flash-lite-latest")
LLM_TEMPERATURE = 0.1
MAX_OUTPUT_TOKENS = 1024

# ──────────────────────────────────────────────
# Embedding Configuration
# ──────────────────────────────────────────────
# Upgraded from all-MiniLM-L6-v2 → BAAI/bge-small-en-v1.5
# BGE (Beijing Academy of AI General Embedding) is specifically fine-tuned
# for retrieval tasks and outperforms MiniLM on MTEB benchmarks (62.7 vs 56.3)
# while keeping the same 384-dim vector space and running fully locally.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# ──────────────────────────────────────────────
# Chunking Configuration
# ──────────────────────────────────────────────
CHUNK_SIZE = 500        # Characters per chunk  (≈ 2-4 sentences)
CHUNK_OVERLAP = 50      # Overlap between chunks (prevents boundary data loss)

# ──────────────────────────────────────────────
# Retrieval Configuration
# ──────────────────────────────────────────────
TOP_K_RESULTS = 5       # Number of chunks retrieved per query

# Hybrid search weights (must sum to 1.0)
# Increase BM25_WEIGHT if exact keyword matching matters more for your docs.
SEMANTIC_WEIGHT = 0.60  # Weight for semantic (embedding) similarity
BM25_WEIGHT     = 0.40  # Weight for BM25 keyword matching

# ──────────────────────────────────────────────
# Vector DB Configuration
# ──────────────────────────────────────────────
CHROMA_DB_PATH = "./chroma_db"                  # Where ChromaDB saves data
COLLECTION_NAME = "documind_collection"         # Name of the ChromaDB collection

# ──────────────────────────────────────────────
# Upload Configuration
# ──────────────────────────────────────────────
UPLOAD_DIR = "./uploads"
ALLOWED_EXTENSIONS = [".pdf", ".txt", ".docx"]

# ──────────────────────────────────────────────
# UI Configuration
# ──────────────────────────────────────────────
APP_TITLE = "DocuMind"
APP_SUBTITLE = "AI-Powered Document Q&A Assistant"
APP_ICON = "🧠"
