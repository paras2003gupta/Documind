<div align="center">

# 🧠 DocuMind
### AI-Powered Document Q&A System

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green)](https://langchain.com)
[![Gemini](https://img.shields.io/badge/Gemini-Flash_Lite-orange?logo=google)](https://aistudio.google.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red?logo=streamlit)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple)](https://trychroma.com)
[![NetworkX](https://img.shields.io/badge/NetworkX-GraphRAG-blue)](https://networkx.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> **A production-grade RAG + GraphRAG system that lets you upload any PDF, DOCX, or TXT document and ask questions about it in plain English. Answers are grounded in your documents with page-level source citations, powered by Hybrid Search (BM25 + Semantic) and a NetworkX Knowledge Graph.**

</div>

---

## 📝 Summary

DocuMind is an intelligent document analysis platform designed to extract precise answers from your knowledge base without hallucinations. By leveraging a dual-retrieval approach that combines traditional keyword matching (BM25) with modern semantic search, and enriching it with a NetworkX-based Knowledge Graph (GraphRAG), DocuMind ensures deep conceptual understanding of your documents. Whether you're an enterprise analyzing reports or a student studying textbooks, DocuMind provides transparent, citation-backed answers directly from your uploaded files, ensuring complete privacy and data security by running locally or in your designated environment.

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 📄 **Multi-format Upload** | PDF, DOCX, TXT — all supported. Tables in DOCX preserved with pipe-separator |
| 🔍 **Hybrid Search** | BM25 keyword search (40%) + Semantic vector search (60%) fused for best results |
| 🕸️ **GraphRAG** | NetworkX Knowledge Graph links chunks by shared entities + sequential order for richer context |
| 🤖 **Grounded Answers** | LLM answers ONLY from your documents — no hallucination |
| 📚 **Source Citations** | Every answer shows which page/file it came from |
| 💬 **Conversation Memory** | Multi-turn chat — ask follow-up questions naturally (last 3 turns) |
| ⚡ **Free to Run** | Gemini free tier (1M tokens/day) + local embedding model (no paid APIs) |
| 🎨 **Premium UI** | Dark glassmorphism design with smooth animations |
| 🔒 **Private** | Documents processed locally; only your question + context go to Gemini |

---

## 🏗️ Architecture

### Indexing Pipeline (runs once per document)
```
PDF / DOCX / TXT
      │
      ▼
document_loader.py  ← PyPDF (PDF) | native python-docx with table support (DOCX) | UTF-8/latin-1 fallback (TXT)
      │
      ▼
text_chunker.py     ← RecursiveCharacterTextSplitter (chunk=500 chars, overlap=50)
      │
      ▼
vector_store.py     ← BAAI/bge-small-en-v1.5 embedding (384-dim, local) → ChromaDB (disk)
      │
      ▼
graph_store.py      ← NetworkX Knowledge Graph
                       Nodes: chunk nodes + entity nodes (proper nouns, acronyms)
                       Edges: chunk↔entity (conceptual) + chunk→chunk (sequential)
```

### Query Pipeline (every question)
```
User Question
      │
      ▼
retriever.py        ← STEP A: Semantic Search (ChromaDB, L2→cosine: 1 - L2²/2)
                    ← STEP B: BM25 Keyword Search (rank_bm25, normalized)
                    ← STEP C: Fusion: hybrid = 0.60×semantic + 0.40×BM25
      │
      ▼
graph_store.py      ← GraphRAG Traversal: seeds → entity neighbors → related chunks
      │              (neighbor score = 0.8 × avg seed score)
      ▼
generator.py        ← Gemini Flash Lite | temp=0.1 | last 3 turns history
                    ← Confidence = 0.40×top_score + 0.60×mean(rest)
      │
      ▼
Answer + Source Citations (file, page, relevance %)
```

---

## 🕸️ What is GraphRAG?

Standard RAG treats every chunk as an isolated island. **GraphRAG** adds a Knowledge Graph layer on top of the Vector DB.

```
"ChromaDB" (entity node)
    │              │
 chunk_0        chunk_5      ← Both mention ChromaDB → linked in graph
    │
[sequential]
    │
 chunk_1
```

After vector search returns seed chunks, we traverse the graph to find:
- **Entity-linked chunks** — other chunks that mention the same concept
- **Sequential chunks** — the next/previous chunk in the original document

This is the same architecture published by **Microsoft Research (2024)** in their GraphRAG paper, implemented here with NetworkX for portfolio scale.

---

## 🗂️ Project Structure

```
documind/
├── app.py                      # 🚀 Main Streamlit application (orchestrator)
├── ARCHITECTURE.md             # 📐 Full system architecture deep-dive
├── knowledge.md                # 📚 Theory guide + 33 interview Q&As
├── requirements.txt            # All dependencies
├── .env.example                # API key template
│
├── core/                       # RAG pipeline modules
│   ├── document_loader.py      # Load PDF (PyPDF), DOCX (python-docx), TXT
│   ├── text_chunker.py         # RecursiveCharacterTextSplitter
│   ├── vector_store.py         # ChromaDB create/load/add/get_all
│   ├── retriever.py            # Hybrid BM25 + Semantic search with L2→cosine fix
│   ├── graph_store.py          # NetworkX GraphRAG: build + traverse
│   └── generator.py            # Gemini LLM prompt + confidence scoring
│
├── config/
│   └── settings.py             # All configurable parameters (one place)
│
├── utils/
│   └── helpers.py              # File utilities
│
├── test_e2e.py                 # ✅ End-to-end pipeline test (no UI needed)
└── test_files/                 # Sample PDF, DOCX, TXT for testing
```

---

## ⚡ Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/paras2003gupta/Documind.git
cd Documind
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install takes 3–5 minutes. The embedding model (~90 MB) downloads automatically on first run.

### 4. Get Your Free Gemini API Key

1. Go to [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account → Click **"Create API Key"** → Copy the key

### 5. Create Your `.env` File

```
GOOGLE_API_KEY=AIzaSy...your_actual_key_here
```

### 6. Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🎬 How to Use

1. **Upload** your documents using the sidebar (PDF, DOCX, or TXT)
2. Click **"Process & Index Documents"** — wait for the progress bar
3. Toggle **GraphRAG** on/off in the sidebar (default: on)
4. **Ask questions** in the chat box
5. View **source citations** below each answer

---

## 🛠️ Tech Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| **Orchestration** | LangChain 0.3 | Pipeline glue — connects all components |
| **Embedding Model** | BAAI/bge-small-en-v1.5 | Text → 384-dim vectors (local, MTEB score 62.7) |
| **Vector Database** | ChromaDB 0.5 | Persistent vector storage + L2 similarity search |
| **Knowledge Graph** | NetworkX | GraphRAG — entity + sequential chunk linking |
| **Keyword Search** | rank-bm25 | BM25Okapi for exact keyword matching |
| **LLM** | Gemini Flash Lite | Answer generation (FREE tier: 1M tokens/day) |
| **UI** | Streamlit 1.38 | Web application interface |
| **PDF Loading** | pypdf 4 | Extract text from PDF files (page-by-page) |
| **DOCX Loading** | python-docx | Tables + paragraphs with structure preserved |

---

## ⚙️ Configuration

All settings are in [`config/settings.py`](config/settings.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per document chunk |
| `CHUNK_OVERLAP` | 50 | Character overlap between chunks |
| `TOP_K_RESULTS` | 5 | Number of chunks retrieved per query |
| `SEMANTIC_WEIGHT` | 0.60 | Weight for semantic search in hybrid fusion |
| `BM25_WEIGHT` | 0.40 | Weight for BM25 keyword search in hybrid fusion |
| `LLM_TEMPERATURE` | 0.1 | LLM randomness (0=deterministic, 1=creative) |
| `LLM_MODEL` | gemini-flash-lite-latest | Gemini model to use |
| `EMBEDDING_MODEL` | BAAI/bge-small-en-v1.5 | Local sentence transformer model |

---

## 🌐 Deployment

### Streamlit Community Cloud (Free — Live at [paras1009doc.streamlit.app](https://paras1009doc.streamlit.app))

1. Push your code to GitHub (`git push origin main`)
2. Streamlit Cloud auto-detects the push via webhook — **no GitHub Actions needed**
3. It pulls the latest code and restarts the app in ~30–60 seconds
4. Add `GOOGLE_API_KEY` in **Streamlit Cloud → Manage app → Secrets**

---

## 🧠 How It Works (Deep Dive)

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for complete technical documentation covering:
- Every module explained with code examples
- All scoring formulas (L2→cosine derivation, hybrid fusion, confidence)
- GraphRAG traversal algorithm step-by-step
- Deployment architecture diagrams
- Design decision trade-off table

See [`knowledge.md`](knowledge.md) for concept explanations and **33 interview Q&As**.

---

## 📝 Common Issues & Fixes

| Error | Fix |
|-------|-----|
| `GOOGLE_API_KEY not found` | Create `.env` file with your key |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` with venv activated |
| `ChromaDB collection already exists` | Click "♻️ Reset All" button in the app |
| `PDF text is empty` | Your PDF may be image-based — use a searchable PDF |
| `Rate limit exceeded` | Wait 1 minute — free tier allows 15 req/min |
| Embedding model slow (first time) | Downloads ~90 MB once; subsequent runs are instant |

---

## 📄 License

MIT License — free to use for personal and commercial projects.

---

## 🙏 Built With

- [LangChain](https://langchain.com) — RAG pipeline framework
- [ChromaDB](https://trychroma.com) — Vector database with persistent storage
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) — Local retrieval-tuned embedding model
- [NetworkX](https://networkx.org) — Knowledge Graph for GraphRAG
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) — BM25 keyword search
- [Google Gemini](https://aistudio.google.com) — LLM for answer generation
- [Streamlit](https://streamlit.io) — Web UI framework

---

*Built as a portfolio project demonstrating RAG, GraphRAG, hybrid search, Knowledge Graphs, LLMs, and applied AI engineering.*
*Architecture inspired by Microsoft Research's GraphRAG paper (2024).*
