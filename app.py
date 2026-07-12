"""
app.py
───────
DocuMind – AI-Powered Document Q&A System
Main Streamlit application entry point.

Run with:
    streamlit run app.py
"""

import os
import tempfile
from pathlib import Path
from typing import List, Optional

import streamlit as st

from core.document_loader import load_document
from core.text_chunker import chunk_documents
from core.vector_store import (
    create_vector_store,
    load_vector_store,
    add_documents_to_store,
    get_collection_stats,
)
from core.retriever import retrieve_relevant_chunks
from core.generator import generate_answer
from utils.helpers import ensure_directories, format_file_size, is_valid_extension
from config.settings import UPLOAD_DIR, ALLOWED_EXTENSIONS


# ══════════════════════════════════════════════════════════════════
#  PAGE CONFIGURATION  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="DocuMind – AI Document Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/parashifi22/documind",
        "About": "DocuMind – RAG-powered document Q&A system built with LangChain + Gemini",
    },
)


# ══════════════════════════════════════════════════════════════════
#  CUSTOM CSS  — premium dark glassmorphism UI
# ══════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* ── Google Font ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── Global Reset ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Dark background ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.04) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
    }

    /* ── Main header card ── */
    .main-header {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.25), rgba(118, 75, 162, 0.25));
        border: 1px solid rgba(102, 126, 234, 0.4);
        border-radius: 20px;
        padding: 2.5rem 2rem;
        text-align: center;
        margin-bottom: 2rem;
        backdrop-filter: blur(20px);
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.2);
    }

    .main-header h1 {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        letter-spacing: -1px;
    }

    .main-header p {
        color: rgba(255, 255, 255, 0.65);
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
        font-weight: 300;
    }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        backdrop-filter: blur(8px);
        margin-bottom: 1rem !important;
    }

    /* ── Source citation card ── */
    .source-card {
        background: rgba(102, 126, 234, 0.10);
        border-left: 3px solid #667eea;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.82rem;
        color: rgba(255, 255, 255, 0.75);
        line-height: 1.5;
    }

    .source-card b {
        color: #a78bfa;
    }

    .source-card .relevance-badge {
        display: inline-block;
        background: rgba(52, 211, 153, 0.15);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.3);
        border-radius: 99px;
        padding: 0.1rem 0.5rem;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* ── Metrics ── */
    [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }

    [data-testid="stMetricValue"] {
        color: #a78bfa !important;
        font-weight: 700 !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.5) !important;
    }

    /* ── File uploader ── */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 2px dashed rgba(102, 126, 234, 0.4) !important;
        border-radius: 12px !important;
    }

    /* ── Expander ── */
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 10px !important;
    }

    /* ── Chat input ── */
    [data-testid="stChatInput"] > div {
        background: rgba(255, 255, 255, 0.06) !important;
        border: 1px solid rgba(102, 126, 234, 0.4) !important;
        border-radius: 14px !important;
    }

    /* ── Progress bar ── */
    [data-testid="stProgress"] > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2) !important;
        border-radius: 99px !important;
    }

    /* ── Section headers ── */
    h2, h3 {
        color: rgba(255, 255, 255, 0.9) !important;
    }

    /* ── Divider ── */
    hr {
        border-color: rgba(255, 255, 255, 0.08) !important;
    }

    /* ── Info / success / error / warning boxes ── */
    [data-testid="stAlert"] {
        border-radius: 10px !important;
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
        background: rgba(102, 126, 234, 0.4);
        border-radius: 3px;
    }

    /* ── Document badge ── */
    .doc-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(52, 211, 153, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.25);
        color: #34d399;
        border-radius: 99px;
        padding: 0.2rem 0.75rem;
        font-size: 0.8rem;
        margin: 0.2rem 0.2rem 0.2rem 0;
        font-weight: 500;
    }

    /* ── Welcome card ── */
    .welcome-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: rgba(255, 255, 255, 0.5);
    }

    .welcome-card .icon { font-size: 3rem; margin-bottom: 1rem; }
    .welcome-card h3 { color: rgba(255, 255, 255, 0.7) !important; }
    .welcome-card p { font-size: 0.9rem; line-height: 1.7; }

    /* ── Step indicator ── */
    .step {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.5rem 0;
        color: rgba(255, 255, 255, 0.6);
        font-size: 0.88rem;
    }
    .step-num {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border-radius: 50%;
        width: 24px;
        height: 24px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.75rem;
        font-weight: 700;
        flex-shrink: 0;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════

def _init_session():
    """Initialise all session-state keys on first load."""
    defaults = {
        "chat_history": [],          # List of {"role": str, "content": str, "sources": list}
        "vector_store": None,        # ChromaDB Chroma instance
        "documents_loaded": [],      # List of file names successfully processed
        "total_chunks": 0,           # Total chunks indexed
        "processing_error": None,    # Last processing error message
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session()
ensure_directories()


# ══════════════════════════════════════════════════════════════════
#  CACHED RESOURCES  (prevent re-loading on every Streamlit rerun)
# ══════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="⏳ Loading embedding model (one-time, ~30s)...")
def _load_embedding_model():
    """Cache the embedding model so it is not reloaded on every rerun."""
    from core.vector_store import get_embedding_model
    return get_embedding_model()


# Pre-warm the embedding model at startup (non-blocking display)
_load_embedding_model()


# ══════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🧠 DocuMind</h1>
    <p>Upload documents · Ask questions · Get grounded, cited answers</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 📁 Document Management")

    # ── File Upload ───────────────────────────────────────────
    uploaded_files = st.file_uploader(
        "Upload Documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        help="Supported formats: PDF, TXT, DOCX",
        key="file_uploader",
    )

    # ── Process Button ────────────────────────────────────────
    process_clicked = st.button(
        "🚀 Process & Index Documents",
        type="primary",
        use_container_width=True,
        disabled=(not uploaded_files),
    )

    if process_clicked and uploaded_files:
        st.session_state.processing_error = None
        os.makedirs(UPLOAD_DIR, exist_ok=True)

        all_new_chunks = []
        progress_bar = st.progress(0, text="Starting...")
        status_text = st.empty()

        try:
            for i, uploaded_file in enumerate(uploaded_files):
                # Save file to disk
                save_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.read())

                status_text.markdown(f"⏳ Processing **{uploaded_file.name}**...")
                progress_bar.progress(
                    int((i / len(uploaded_files)) * 70),
                    text=f"Loading {i+1}/{len(uploaded_files)}..."
                )

                # Load and chunk
                docs = load_document(save_path)
                chunks = chunk_documents(docs)
                all_new_chunks.extend(chunks)

                # Track loaded file names
                if uploaded_file.name not in st.session_state.documents_loaded:
                    st.session_state.documents_loaded.append(uploaded_file.name)

            # Embed and store
            status_text.markdown("🧮 Embedding chunks into vector database...")
            progress_bar.progress(75, text="Embedding...")

            if st.session_state.vector_store is None:
                st.session_state.vector_store = create_vector_store(all_new_chunks)
            else:
                add_documents_to_store(all_new_chunks, st.session_state.vector_store)

            # Update stats
            if st.session_state.vector_store:
                stats = get_collection_stats(st.session_state.vector_store)
                st.session_state.total_chunks = stats["total_chunks"]

            progress_bar.progress(100, text="Done!")
            status_text.empty()
            st.success(
                f"✅ Indexed **{len(uploaded_files)}** file(s) → "
                f"**{len(all_new_chunks)}** chunks embedded"
            )

        except Exception as e:
            st.session_state.processing_error = str(e)
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Processing failed: {e}")

    # ── Loaded Documents List ─────────────────────────────────
    if st.session_state.documents_loaded:
        st.markdown("---")
        st.markdown("#### 📚 Indexed Documents")
        for doc_name in st.session_state.documents_loaded:
            st.markdown(
                f'<span class="doc-badge">📄 {doc_name}</span>',
                unsafe_allow_html=True,
            )

    # ── Settings ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### ⚙️ Settings")

    top_k = st.slider(
        "Chunks to Retrieve (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
        help="Higher = more context given to AI, but may add noise.",
    )

    show_sources = st.toggle(
        "Show Source Citations",
        value=True,
        help="Display which document pages were used to generate the answer.",
    )

    # ── Clear Actions ─────────────────────────────────────────
    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    with col_b:
        if st.button("♻️ Reset All", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.vector_store = None
            st.session_state.documents_loaded = []
            st.session_state.total_chunks = 0
            # Also delete ChromaDB data from disk
            import shutil
            if os.path.exists("./chroma_db"):
                shutil.rmtree("./chroma_db")
            st.success("Reset complete.")
            st.rerun()

    # ── Stats Panel ───────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 📊 Stats")

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Documents",
            len(st.session_state.documents_loaded),
        )
    with col2:
        st.metric(
            "Chunks",
            st.session_state.total_chunks,
        )

    st.metric(
        "Conversations",
        len([m for m in st.session_state.chat_history if m["role"] == "user"]),
    )

    # ── How to Use ────────────────────────────────────────────
    st.markdown("---")
    with st.expander("❓ How to Use", expanded=False):
        st.markdown("""
        <div class="step"><span class="step-num">1</span> Upload your PDF, TXT, or DOCX files</div>
        <div class="step"><span class="step-num">2</span> Click "Process & Index Documents"</div>
        <div class="step"><span class="step-num">3</span> Wait for indexing to complete (~30s)</div>
        <div class="step"><span class="step-num">4</span> Ask questions in the chat box</div>
        <div class="step"><span class="step-num">5</span> View source citations below each answer</div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
#  MAIN CHAT AREA
# ══════════════════════════════════════════════════════════════════

chat_col, stats_col = st.columns([3, 1])

with chat_col:

    # ── No documents yet — Welcome screen ────────────────────
    if not st.session_state.documents_loaded:
        st.markdown("""
        <div class="welcome-card">
            <div class="icon">📂</div>
            <h3>No Documents Indexed Yet</h3>
            <p>
                Upload your PDF, DOCX, or TXT files using the sidebar panel.<br>
                Once processed, you can ask questions about them in plain English.<br><br>
                <strong>Supported formats:</strong> PDF · DOCX · TXT
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("### 💬 Chat with Your Documents")

        # 1. Create a container for messages to stay above the chat input box
        messages_container = st.container()

        # 2. Render the chat input at the bottom
        user_prompt = st.chat_input(
            placeholder="Ask anything about your documents...",
            key="chat_input",
        )

        # 3. Render historical messages inside the container
        with messages_container:
            for message in st.session_state.chat_history:
                role = message["role"]
                content = message["content"]
                sources = message.get("sources", [])

                with st.chat_message(role, avatar="🧑" if role == "user" else "🧠"):
                    st.markdown(content)

                    # Show sources if they exist and toggle is on
                    if role == "assistant" and sources and show_sources:
                        with st.expander("📚 Source Citations", expanded=False):
                            for src in sources:
                                relevance_pct = f"{src['relevance_score']:.0%}"
                                st.markdown(f"""
                                <div class="source-card">
                                    📄 <b>{src['file']}</b>
                                    &nbsp;·&nbsp; Page: {src['page']}
                                    &nbsp;·&nbsp; <span class="relevance-badge">{relevance_pct}</span>
                                    <br><br>
                                    <i>"{src['preview']}"</i>
                                </div>
                                """, unsafe_allow_html=True)

        # 4. Handle new prompt submission (rendered inside the container context)
        if user_prompt:
            if st.session_state.vector_store is None:
                st.error("⚠️ Please process your documents first using the sidebar.")
            else:
                with messages_container:
                    # Display user message immediately
                    with st.chat_message("user", avatar="🧑"):
                        st.markdown(user_prompt)

                    # Add to history
                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": user_prompt,
                    })

                    # Generate and display assistant response
                    with st.chat_message("assistant", avatar="🧠"):
                        with st.spinner("Thinking..."):
                            # Retrieve
                            chunks = retrieve_relevant_chunks(
                                user_prompt,
                                st.session_state.vector_store,
                                k=top_k,
                            )

                            # Generate
                            response = generate_answer(
                                query=user_prompt,
                                retrieved_chunks=chunks,
                                chat_history=st.session_state.chat_history[:-1],
                            )

                        # Display answer
                        st.markdown(response["answer"])

                        # Display sources
                        if response["sources"] and show_sources:
                            with st.expander("📚 Source Citations", expanded=True):
                                for src in response["sources"]:
                                    relevance_pct = f"{src['relevance_score']:.0%}"
                                    st.markdown(f"""
                                    <div class="source-card">
                                        📄 <b>{src['file']}</b>
                                        &nbsp;·&nbsp; Page: {src['page']}
                                        &nbsp;·&nbsp; <span class="relevance-badge">{relevance_pct}</span>
                                        <br><br>
                                        <i>"{src['preview']}"</i>
                                    </div>
                                    """, unsafe_allow_html=True)

                # Save assistant response to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": response["answer"],
                    "sources": response["sources"],
                })
                # Trigger a rerun so the state is solidified and the history loop renders cleanly
                st.rerun()


# ══════════════════════════════════════════════════════════════════
#  SIDEBAR STATS COLUMN  (right side)
# ══════════════════════════════════════════════════════════════════

with stats_col:
    if st.session_state.documents_loaded:
        st.markdown("### 📈 Session")
        st.metric("Questions Asked",
                  len([m for m in st.session_state.chat_history if m["role"] == "user"]))
        st.metric("Documents", len(st.session_state.documents_loaded))
        st.metric("Chunks Indexed", st.session_state.total_chunks)

        st.markdown("---")
        st.markdown("### ℹ️ Pipeline Info")
        st.info(
            "**Embedding:** all-MiniLM-L6-v2\n\n"
            "**LLM:** Gemini (Flash Lite)\n\n"
            "**Vector DB:** ChromaDB\n\n"
            "**Framework:** LangChain"
        )

    else:
        st.markdown("### 🔧 Tech Stack")
        st.info(
            "🔗 LangChain\n\n"
            "🧮 ChromaDB\n\n"
            "🤗 Sentence-Transformers\n\n"
            "💎 Gemini (Flash Lite)\n\n"
            "🎨 Streamlit"
        )
