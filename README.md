# 🧠 DocuMind – AI-Powered Document Q&A System

> **A production-ready RAG (Retrieval-Augmented Generation) system that lets you upload any PDF, DOCX, or TXT document and ask questions about it in plain English. Answers are grounded in your documents with page-level source citations.**

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green)](https://langchain.com)
[![Gemini](https://img.shields.io/badge/Gemini-1.5_Flash-orange?logo=google)](https://aistudio.google.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red?logo=streamlit)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5-purple)](https://trychroma.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 📄 **Multi-format Upload** | PDF, DOCX, TXT — all supported |
| 🔍 **Semantic Search** | Meaning-based retrieval, not just keyword matching |
| 🤖 **Grounded Answers** | LLM answers ONLY from your documents — no hallucination |
| 📚 **Source Citations** | Every answer shows which page/file it came from |
| 💬 **Conversation Memory** | Multi-turn chat — ask follow-up questions naturally |
| ⚡ **Free to Run** | Gemini free tier (1M tokens/day) + local embedding model |
| 🎨 **Premium UI** | Dark glassmorphism design with smooth animations |
| 🔒 **Private** | Documents processed locally, only your question goes to Gemini |

---

## 🏗️ Architecture

```
INDEXING PIPELINE (once per document)
──────────────────────────────────────
PDF/DOCX/TXT → Text Extract → Chunking (500 chars, 50 overlap)
  → Embedding (all-MiniLM-L6-v2, LOCAL) → ChromaDB (disk storage)

QUERY PIPELINE (every question)
────────────────────────────────
Question → Embed → Similarity Search (Top-5)
  → Build Prompt → Gemini 1.5 Flash API → Answer + Citations
```

---

## 🗂️ Project Structure

```
documind/
├── app.py                      # 🚀 Main Streamlit application
├── test_pipeline.py            # ✅ End-to-end pipeline test (no UI)
├── requirements.txt            # All dependencies
├── .env.example                # API key template
├── .gitignore
│
├── core/                       # RAG pipeline modules
│   ├── document_loader.py      # Load PDF, DOCX, TXT files
│   ├── text_chunker.py         # Split into overlapping chunks
│   ├── vector_store.py         # ChromaDB create/load/add/stats
│   ├── retriever.py            # Cosine similarity search
│   └── generator.py            # Gemini LLM answer generation
│
├── config/
│   └── settings.py             # All configurable parameters
│
├── utils/
│   └── helpers.py              # File utilities and helpers
│
├── .streamlit/
│   └── config.toml             # Streamlit theme configuration
│
└── knowledge.md                # Full theoretical guide (read this first)
```

---

## ⚡ Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/parashifi22/documind.git
cd documind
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
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the key

### 5. Create Your `.env` File

```bash
# Copy the template
copy .env.example .env   # Windows
cp .env.example .env     # Mac/Linux

# Open .env and replace the placeholder with your actual key
```

Your `.env` file should look like:
```
GOOGLE_API_KEY=AIzaSy...your_actual_key_here
```

### 6. Test the Pipeline (Optional but Recommended)

```bash
python test_pipeline.py
```

If this prints an answer, everything is working. ✅

### 7. Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🎬 How to Use

1. **Upload** your documents using the sidebar (PDF, DOCX, or TXT)
2. Click **"Process & Index Documents"** — wait for the progress bar
3. **Ask questions** in the chat box
4. View **source citations** below each answer

---

## 🛠️ Tech Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| **Orchestration** | LangChain 0.3 | Pipeline glue — connects all components |
| **Embedding Model** | all-MiniLM-L6-v2 | Text → 384-dim vectors (runs locally, FREE) |
| **Vector Database** | ChromaDB 0.5 | Persistent vector storage + similarity search |
| **LLM** | Gemini 1.5 Flash | Answer generation (FREE tier available) |
| **UI** | Streamlit 1.38 | Web application interface |
| **PDF Loading** | pypdf 4 | Extract text from PDF files |
| **DOCX Loading** | python-docx 1 | Extract text from Word documents |

---

## ⚙️ Configuration

All settings are in [`config/settings.py`](config/settings.py):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 500 | Characters per document chunk |
| `CHUNK_OVERLAP` | 50 | Character overlap between chunks |
| `TOP_K_RESULTS` | 5 | Number of chunks retrieved per query |
| `LLM_TEMPERATURE` | 0.1 | LLM randomness (0=deterministic, 1=creative) |
| `LLM_MODEL` | gemini-1.5-flash | Gemini model to use |
| `EMBEDDING_MODEL` | all-MiniLM-L6-v2 | Sentence transformer model |

---

## 🌐 Deployment

### Streamlit Community Cloud (Free)

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo, set main file: `app.py`
4. Add `GOOGLE_API_KEY` in **Secrets** (sidebar → Manage app → Secrets)
5. Deploy → get a public URL!

### Hugging Face Spaces (Free)

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select SDK: `Streamlit`
3. Push code and add `GOOGLE_API_KEY` in Space Settings → Secrets

---

## 🧠 How It Works (Simplified)

```
1. You upload a 50-page PDF
2. System reads all 50 pages
3. Pages are split into ~300 focused chunks (500 chars each)
4. Each chunk is converted into a 384-number vector by a local AI model
5. All vectors are stored in ChromaDB on your disk

6. You ask: "What is the refund policy?"
7. Your question is also converted to a 384-number vector
8. ChromaDB finds the 5 most similar chunk vectors (highest cosine similarity)
9. Those 5 chunks + your question + instructions are sent to Gemini
10. Gemini reads only those chunks and writes a grounded answer
11. You see the answer + which pages it came from
```

---

## 🎓 Concepts Covered

Read [`knowledge.md`](knowledge.md) for full explanations of:

- **LLMs** — What they are and how they work
- **Hallucination** — Why it happens and how RAG reduces it
- **Embeddings** — Converting text to meaningful vectors
- **Vector Databases** — Storing and searching embeddings
- **Chunking** — Why and how we split documents
- **Cosine Similarity** — How semantic search works
- **Prompt Engineering** — Building effective prompts

---

## 📝 Common Issues & Fixes

| Error | Fix |
|-------|-----|
| `GOOGLE_API_KEY not found` | Create `.env` file from `.env.example` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` with venv activated |
| `ChromaDB collection already exists` | Click "♻️ Reset All" button in the app |
| `PDF text is empty` | Your PDF may be image-based — use a searchable PDF |
| `Rate limit exceeded` | Wait 1 minute — free tier allows 15 req/min |
| Embedding model slow (first time) | It downloads ~90 MB once; subsequent runs are instant |

---

## 📄 License

MIT License — free to use for personal and commercial projects.

---

## 🙏 Built With

- [LangChain](https://langchain.com) — RAG pipeline framework
- [ChromaDB](https://trychroma.com) — Vector database
- [Sentence Transformers](https://www.sbert.net) — Local embedding model
- [Google Gemini](https://aistudio.google.com) — LLM for generation
- [Streamlit](https://streamlit.io) — Web UI framework

---

*Built as a portfolio project demonstrating RAG, LLMs, vector search, and applied AI engineering.*
