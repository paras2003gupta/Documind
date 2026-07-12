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
LLM_MODEL = "gemini-2.0-flash"   # Current free-tier Gemini model (updated 2025)
LLM_TEMPERATURE = 0.1             # Low = more factual, deterministic answers
MAX_OUTPUT_TOKENS = 1024          # Maximum tokens in the generated answer

# ──────────────────────────────────────────────
# Embedding Configuration
# ──────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # Free, runs locally (~90 MB download)

# ──────────────────────────────────────────────
# Chunking Configuration
# ──────────────────────────────────────────────
CHUNK_SIZE = 500        # Characters per chunk  (≈ 2-4 sentences)
CHUNK_OVERLAP = 50      # Overlap between chunks (prevents boundary data loss)

# ──────────────────────────────────────────────
# Retrieval Configuration
# ──────────────────────────────────────────────
TOP_K_RESULTS = 5       # Number of chunks retrieved per query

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
