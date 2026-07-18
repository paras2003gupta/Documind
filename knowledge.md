# 🧠 DocuMind – Complete Knowledge Base
### Everything You Need to Understand Before Building a RAG + GraphRAG System
> This covers: RAG, Embeddings, Vector DB (ChromaDB), Hybrid Search (BM25 + Semantic), GraphRAG (NetworkX Knowledge Graph), and Gemini LLM.

---

## 📚 Table of Contents

1. [The Big Picture – What Are We Building?](#1-the-big-picture)
2. [What is an AI / LLM?](#2-what-is-an-ai--llm)
3. [The Problem with LLMs (Why RAG Exists)](#3-the-problem-with-llms)
4. [What is RAG?](#4-what-is-rag)
5. [What are Embeddings?](#5-what-are-embeddings)
6. [What is a Vector Database?](#6-what-is-a-vector-database)
7. [What is Chunking?](#7-what-is-chunking)
8. [What is Similarity Search?](#8-what-is-similarity-search)
9. [What is Prompt Engineering?](#9-what-is-prompt-engineering)
10. [How All Pieces Connect (Full Flow)](#10-how-all-pieces-connect)
11. [The Tools We Use & Why](#11-the-tools-we-use--why)
12. [Advanced Architecture & Custom Features (Chroma Correction & GraphRAG)](#12-advanced-architecture)
13. [Glossary – Quick Reference](#13-glossary)

---

## 1. The Big Picture

### 🎯 What are we building?

Imagine you have a 200-page company manual. You want to ask it questions like:
- *"What is the leave policy?"*
- *"How do I apply for reimbursement?"*

Normally you'd scroll through 200 pages manually. That's painful.

**DocuMind lets you upload that document and just ask your question in plain English. It finds the answer and tells you exactly which page it came from.**

It works for any document — research papers, legal contracts, textbooks, reports — anything.

This is powered by a concept called **RAG** (Retrieval-Augmented Generation).

---

### 🗺️ The 30-Second Map of What Happens

```
YOU UPLOAD A DOCUMENT (PDF / DOCX / TXT)
      │
      ▼
[INDEXING PIPELINE — runs once]
      │
System reads every page and breaks it into small pieces (chunks)
      │
      ▼
Each chunk gets converted into a list of 384 numbers (a "vector")
using BAAI/bge-small-en-v1.5 — runs fully on your computer
      │
      ▼
All vectors stored in ChromaDB (saved to disk — survives restarts)
      │
      ▼
A Knowledge Graph (NetworkX) is built:
  - Chunks linked to entities they mention (ChromaDB, BM25, etc.)
  - Chunks linked to adjacent chunks (document reading order)
      │
      ▼
[QUERY PIPELINE — runs every question]
      │
YOU ASK A QUESTION
      │
      ▼
Hybrid Search:
  → Semantic: question vector vs stored vectors (meaning-based)
  → BM25: exact keyword matching (like Google search)
  → Combine both: hybrid_score = 0.60×semantic + 0.40×BM25
      │
      ▼
GraphRAG: traverse the Knowledge Graph from those results
  → Find other chunks that share the same entities
  → Find adjacent sequential chunks
  → Richer context without extra query cost
      │
      ▼
All found chunks + your question sent to Gemini (AI)
      │
      ▼
Gemini reads ONLY those chunks and writes a grounded answer
      │
      ▼
YOU GET AN ANSWER + WHICH PAGE IT CAME FROM
```

Every step in this map is a concept we explain below.

---

## 2. What is an AI / LLM?

### 🤖 What is Artificial Intelligence?

Artificial Intelligence (AI) is software that can perform tasks that normally require human thinking — like understanding language, recognizing images, writing text, or making decisions.

AI is not magic. It's math — specifically, a type of math called **machine learning**, where a program learns patterns from enormous amounts of data.

---

### 📖 What is an LLM?

**LLM = Large Language Model**

An LLM is a specific type of AI that is trained to understand and generate human language.

Examples you may have heard of:
- **ChatGPT** — made by OpenAI
- **Gemini** — made by Google *(this is what we use)*
- **Claude** — made by Anthropic
- **LLaMA** — made by Meta

**How was it trained?**

An LLM was trained on billions of web pages, books, articles, and code. During training, it was shown text and asked to predict the next word, millions of times, until it became extremely good at understanding and generating language.

Think of it like this:

> A person who has read every book ever written, every Wikipedia article, every Reddit post, and every research paper — and can discuss any topic fluently.

---

### 💬 How Does an LLM Work (Simply)?

When you type a message to ChatGPT or Gemini, here is what happens:

```
Your text:  "What is the capital of France?"
      │
      ▼
LLM reads your words as numbers (tokens)
      │
      ▼
Runs through billions of mathematical operations (neural network)
      │
      ▼
Predicts the most likely next word, then the next, then the next...
      │
      ▼
Output: "The capital of France is Paris."
```

The LLM does not "look up" the answer — it **generates** the answer based on patterns it learned during training. This is both its superpower and its weakness.

---

### 🧩 What is a Token?

LLMs do not read word by word — they read in **tokens**.

A token is roughly:
- 1 common word = 1 token (`"the"`, `"cat"`, `"Paris"`)
- A long/rare word = 2–3 tokens (`"unbelievable"` → `["un", "believ", "able"]`)
- A number = usually 1 token per digit

**Why does this matter?**

LLMs have a **context window limit** — the maximum number of tokens they can process at once. Gemini 1.5 Flash can handle ~1 million tokens, but older models like GPT-3.5 could only handle ~4,000.

This is why we cannot just paste an entire 200-page PDF into the AI — it would exceed the token limit (and be too expensive/slow anyway). Instead, we find only the relevant pages and send those.

---

## 3. The Problem with LLMs

### ❗ Problem 1: LLMs Do Not Know YOUR Documents

When you ask Gemini about a company policy PDF you uploaded, Gemini was NOT trained on your private document. It has no idea what's in your file.

```
You:    "What is the leave policy in our HR document?"
Gemini: "I don't have access to your HR document.
         Generally speaking, most companies offer 10-20 days of leave..."
```

Gemini just guesses based on general training data. That's useless for your specific document.

---

### ❗ Problem 2: Hallucination

LLMs sometimes **make up** information that sounds confident but is completely wrong.

This happens because the model is always trying to generate the "most likely next word." If it does not actually know the answer, it still generates something that sounds plausible.

```
You:    "What does page 47 of our contract say about refunds?"
LLM:    "Page 47 states that refunds must be requested within 30 days..."
         ← THIS MIGHT BE COMPLETELY MADE UP
```

This is called **hallucination** — the LLM fabricates information.

---

### ❗ Problem 3: Training Data is Outdated

LLMs have a **knowledge cutoff** date. Gemini was trained on data up to a certain point. It does not know about events after that date.

---

### ✅ The Solution: RAG

RAG solves all three problems:
1. You provide your own documents → LLM now knows YOUR data
2. LLM is instructed to answer ONLY from provided documents → less hallucination
3. Documents can be updated anytime → always current

---

## 4. What is RAG?

### 🔍 RAG = Retrieval-Augmented Generation

Let's break down the name:

| Word | Meaning |
|------|---------|
| **Retrieval** | Find and fetch relevant pieces of your documents |
| **Augmented** | Add that retrieved information to the AI's input |
| **Generation** | The AI generates (writes) the answer |

---

### 📚 A Library Analogy

Imagine you are a student who needs to answer an exam question:

**Without RAG (pure LLM):**
- You walk into the exam hall and answer from memory only
- Your memory might be wrong, outdated, or you might guess

**With RAG:**
- You walk into the exam hall with an open-book policy
- Before answering, you look up the relevant chapter in your textbook
- You write your answer based on what you JUST READ
- Your answer is grounded in real, verifiable source material

The "looking up the relevant chapter" part = **Retrieval**
The "writing the answer based on what you read" part = **Generation**
Combining both = **RAG**

---

### 🔄 RAG in Two Phases

**Phase 1: Indexing (happens once per document)**
```
Document → Read Text → Split into Chunks → Convert to Vectors → Store in Database
```

**Phase 2: Querying (happens every time a user asks a question)**
```
Question → Convert to Vector → Find Similar Chunks → Send to LLM → Get Answer
```

---

## 5. What are Embeddings?

This is the most important concept to understand. Everything else depends on it.

### 🔢 What is an Embedding?

An **embedding** is a way to convert text into a list of numbers (called a **vector**) that captures the *meaning* of the text.

```
"I love dogs"      →  [0.21, -0.54,  0.88,  0.12, -0.33, ...]  (384 numbers)
"I adore puppies"  →  [0.20, -0.53,  0.87,  0.11, -0.31, ...]  (very similar!)
"Stock market"     →  [-0.71, 0.31, -0.22, -0.88,  0.54, ...]  (very different)
```

Notice:
- "I love dogs" and "I adore puppies" have **similar** numbers → **similar meaning**
- "Stock market" has **very different** numbers → **different meaning**

The numbers themselves do not mean anything individually — it is the **pattern** of all 384 numbers together that encodes the meaning.

---

### 🗺️ The Map Analogy

Imagine a **map of meaning** — a giant 384-dimensional space where every piece of text has a location.

- All texts about "dogs" are clustered together in one corner
- All texts about "finance" are clustered in another corner
- "Cats" and "dogs" are near each other (both are pets)
- "Stock market" and "cats" are far apart

```
              MEANING SPACE (simplified to 2D)

                dogs 🐕  cats 🐈
                     pets 🐾

                                        finance 💰
                                        stocks 📈
                                        banking 🏦

       geography 🌍
       maps 🗺️   cities 🏙️
```

When you ask a question, you find your location on this map. Then you look at what is nearby — those are the most semantically similar documents.

---

### 🧪 Why Not Just Search for Keywords?

Good question! Let's compare:

**Keyword Search:**
```
Query:    "How do I request vacation?"
Document: "Submit a leave application form to HR"

❌ No match! The words "vacation" and "leave application" are different,
   even though they mean the same thing.
```

**Embedding / Semantic Search:**
```
Query:    "How do I request vacation?"   →  [0.21, 0.44, -0.12, ...]
Document: "Submit a leave application"  →  [0.20, 0.43, -0.11, ...]

✅ Match! The vectors are similar because the MEANING is similar,
   even though the exact words are different.
```

This is why embeddings are powerful — they understand **meaning**, not just exact words.

---

### 🤖 What Creates Embeddings?

An **Embedding Model** — a special AI model trained specifically to convert text to vectors.

We use: **`all-MiniLM-L6-v2`** from the `sentence-transformers` library.

Why this one?
- ✅ Free and open-source
- ✅ Runs on your computer (no internet needed after first download)
- ✅ Small and fast (~90MB)
- ✅ Produces 384-dimensional vectors of excellent quality
- ✅ Used by thousands of production systems

> **Important:** We use the SAME embedding model for both documents and questions. This ensures they end up in the same "meaning space" and can be compared fairly.

---

## 6. What is a Vector Database?

### 🗄️ The Problem with Regular Databases

A regular database (like Excel or MySQL) stores data in rows and columns:

```
| ID | Name  | Age | City   |
|----|-------|-----|--------|
| 1  | Alice | 25  | Mumbai |
| 2  | Bob   | 30  | Delhi  |
```

You can search: "Find everyone in Mumbai" (exact match) or "Find everyone under 30" (range).

But you **cannot** ask: "Find me the most semantically similar row to this vector: [0.21, -0.54, 0.88, ...]"

Regular databases are not built for vectors.

---

### 🧲 What is a Vector Database?

A **Vector Database** is a special database designed to store vectors and find the ones most similar to a query vector — quickly, even with millions of vectors.

Think of it like a **smart search engine for meaning**.

```
Stored entries:
  "Annual leave is 20 days per year"      →  vector: [0.22, 0.43, -0.09, ...]
  "Refunds processed in 5 business days"  →  vector: [-0.31, 0.12, 0.55, ...]
  "Expense claims must be submitted..."   →  vector: [-0.10, 0.38, -0.44, ...]

Query:
  "How many vacation days do I get?"      →  vector: [0.20, 0.45, -0.10, ...]

Result:
  → "Annual leave is 20 days per year" matches! (vectors are most similar)
```

---

### 💾 We Use ChromaDB

**ChromaDB** is a lightweight, open-source vector database that:
- Runs completely on your computer (no server needed)
- Saves data to disk (persistent — data survives restarts)
- Is free and beginner-friendly
- Is perfect for projects of our size (up to millions of chunks)

When you restart your app, ChromaDB reloads the stored vectors from disk — you do not need to re-process your documents.

---

### 🆚 ChromaDB vs Other Options

| Database | Best For | Notes |
|----------|----------|-------|
| **ChromaDB** | Learning, small projects | What we use — runs locally |
| **FAISS** | Speed-critical systems | Facebook's library, in-memory only |
| **Pinecone** | Large production systems | Cloud-hosted, paid |
| **Weaviate** | Enterprise use | Complex setup |

ChromaDB is the right choice for learning and portfolio projects.

---

## 7. What is Chunking?

### ✂️ Why We Cut Documents into Pieces

Imagine you have a 100-page PDF. You cannot embed the entire 100 pages as one vector — it would lose all the detail. Everything would average out to a vague blob of meaning.

Instead, we cut it into small, focused pieces called **chunks**.

Each chunk is typically 300–500 characters long and covers one specific idea.

**Before chunking (one big blob):**
```
[Chapter 1: The company was founded in 1990. Our mission is to...
 Chapter 2: Leave policy states 20 days per year. You must apply...
 Chapter 3: Expense claims must be submitted within 30 days...]
```

**After chunking (focused pieces):**
```
Chunk 1: "The company was founded in 1990. Our mission is to..."
Chunk 2: "Leave policy states 20 days per year. You must apply..."
Chunk 3: "Expense claims must be submitted within 30 days..."
```

Now each chunk can be independently embedded and searched.

---

### 🔗 What is Overlap?

When cutting chunks, we add a small **overlap** between consecutive chunks.

**Why?** Because important information might fall at the boundary between two chunks and get split awkwardly.

```
WITHOUT overlap:
  Chunk 1: "The leave policy allows 20 days per year. Applications must"
  Chunk 2: "be submitted 14 days in advance to your manager."
            ← Chunk 2 makes no sense alone!

WITH 50-character overlap:
  Chunk 1: "The leave policy allows 20 days per year. Applications must be"
  Chunk 2: "Applications must be submitted 14 days in advance to your manager."
                    ↑ repeated for context — now Chunk 2 makes sense alone!
```

The overlap ensures that a sentence cut in half still makes sense in both chunks.

---

### 📐 What Chunk Size Should We Use?

We use **500 characters** with **50 characters of overlap**.

| Chunk Size | Problem |
|-----------|---------|
| Too small (< 100 chars) | Loses context — a chunk might just say "the refund policy" with no details |
| Too large (> 2000 chars) | Too noisy — mixes multiple topics, making retrieval imprecise |
| **500 chars (our choice)** | Sweet spot — usually 2–4 sentences, focused and retrievable |

---

### 🔤 RecursiveCharacterTextSplitter

We use LangChain's `RecursiveCharacterTextSplitter` which is smarter than just cutting every 500 characters blindly:

```
It tries to split at these points (in order of preference):
  1. Double newlines (\n\n) — paragraph breaks   ← prefers this
  2. Single newlines (\n) — line breaks
  3. Periods (.) — sentence ends
  4. Spaces — word boundaries
  5. Individual characters — absolute last resort
```

It always tries the least disruptive split first, keeping sentences and paragraphs intact whenever possible.

---

## 8. What is Similarity Search?

### 📏 Cosine Similarity

Once everything is stored as vectors, how do we find the most relevant chunks for a query?

We use **Cosine Similarity** — a mathematical formula that measures how similar two vectors are.

**The key insight:** Think of each vector as an arrow pointing in a direction in space.

```
Arrow A (meaning: "vacation policy") → points north-east
Arrow B (meaning: "annual leave rules") → points almost north-east
Arrow C (meaning: "stock market crash") → points south-west
```

- Arrows A and B point in almost the **same direction** → High similarity → Same topic
- Arrow C points in a completely **different direction** → Low similarity → Different topic

Cosine similarity measures the **angle** between two arrows:
- Same direction (angle = 0°) → Similarity = **1.0** (identical meaning)
- Perpendicular (angle = 90°) → Similarity = **0.0** (unrelated)
- Opposite direction (angle = 180°) → Similarity = **-1.0** (opposite meaning)

---

### 🔍 The Search Process Step by Step

```
User asks: "How many vacation days do I get?"
              │
              ▼
Embed question → [0.20, 0.45, -0.10, ...]
              │
              ▼
Compare with ALL stored chunk vectors:
  Chunk 1: [0.21, 0.44, -0.11, ...]  →  Similarity: 0.98  ✅ Very relevant
  Chunk 2: [0.22, 0.43, -0.09, ...]  →  Similarity: 0.97  ✅ Very relevant
  Chunk 3: [-0.30, 0.10, 0.88, ...]  →  Similarity: 0.12  ❌ Not relevant
  Chunk 4: [0.19, 0.46, -0.12, ...]  →  Similarity: 0.95  ✅ Relevant
  ...
              │
              ▼
Return TOP 5 most similar chunks (TOP_K = 5)
```

**TOP_K = 5** means we retrieve the 5 most relevant chunks. This number is configurable — higher means more context but also more noise.

---

## 9. What is Prompt Engineering?

### 📝 What is a Prompt?

A **prompt** is the full text you send to an LLM as input. It is not just your question — it includes instructions, context, rules, and conversation history.

Think of it as the "briefing document" you give to the AI before it answers.

---

### 🏗️ Anatomy of a RAG Prompt

In our system, we build a prompt with 4 parts every time a user asks a question:

```
┌─────────────────────────────────────────────────────┐
│  PART 1: SYSTEM INSTRUCTIONS                        │
│                                                     │
│  "You are DocuMind. Answer ONLY from the            │
│   provided context. If the answer is not found,    │
│   say 'I don't know.' Be concise and cite sources." │
├─────────────────────────────────────────────────────┤
│  PART 2: RETRIEVED CONTEXT (from your document)    │
│                                                     │
│  [Source 1: Page 12 of HR_policy.pdf]              │
│  "Annual leave entitlement is 20 days per year     │
│   for all full-time employees..."                  │
│                                                     │
│  [Source 2: Page 13 of HR_policy.pdf]              │
│  "Leave applications must be submitted at          │
│   least 14 days in advance..."                     │
├─────────────────────────────────────────────────────┤
│  PART 3: CONVERSATION HISTORY (last few messages)  │
│                                                     │
│  User: "What is the sick leave policy?"            │
│  AI:   "Sick leave is 10 days per year..."         │
├─────────────────────────────────────────────────────┤
│  PART 4: CURRENT USER QUESTION                     │
│                                                     │
│  "How many vacation days do I get?"                │
└─────────────────────────────────────────────────────┘
              │
              ▼
         Gemini API
              │
              ▼
    Answer + Source Citations
```

The LLM receives all 4 parts together and generates an answer grounded in the context.

---

### 🎯 Why is This Powerful?

By providing the retrieved context, we essentially **teach the LLM about your document temporarily**. The LLM does not need to have been trained on your document — we just paste the relevant parts directly into the prompt.

The system instruction "Answer ONLY from the context" is critical because it prevents the LLM from going off-script and hallucinating.

---

### 💬 What is Conversation Memory?

Our system supports **multi-turn conversations** — you can ask follow-up questions:

```
You:  "What is the leave policy?"
AI:   "You get 20 days of annual leave per year."

You:  "How do I apply for it?"     ← follow-up question
                ↑
      "it" refers to "leave" — the AI must remember the previous message

AI:   "You apply by submitting a form to HR 14 days in advance."
      (AI correctly understood "it" = "leave" from history)
```

We keep the last 3–6 messages in the prompt as "conversation history" so the AI has context for follow-up questions.

---

## 10. How All Pieces Connect

### 🔄 The Complete System — Traced Step by Step

Let's trace a real example from start to finish:

---

**You upload `company_handbook.pdf` (50 pages)**

**Step 1 — Text Extraction**
```
Tool: PyPDF (pypdf library)

Reads all 50 pages
→ Produces 50 text strings (one per page)
→ Each string has metadata: { source: "company_handbook.pdf", page: 3 }
```

**Step 2 — Chunking**
```
Tool: RecursiveCharacterTextSplitter (LangChain)

Breaks 50 pages into ~400 chunks
→ Each chunk: ~500 characters
→ Metadata is preserved on every chunk
```

**Step 3 — Embedding**
```
Tool: all-MiniLM-L6-v2 (sentence-transformers)

Converts each chunk to a 384-number vector
→ 400 chunks → 400 vectors
→ Takes ~30-60 seconds (model downloads once, then runs locally)
```

**Step 4 — Storage**
```
Tool: ChromaDB

Stores all 400 entries on disk in chroma_db/ folder:
  { vector: [0.21, -0.54, ...], text: "Annual leave is 20 days...", metadata: {page: 12} }
  { vector: [-0.31, 0.12, ...], text: "Expense claims within 30 days...", metadata: {page: 34} }
  ... (400 total entries)

✅ Indexing complete. This only runs ONCE per document.
```

---

**You ask: "How many vacation days do I get?"**

**Step 5 — Embed the Question**
```
Tool: same all-MiniLM-L6-v2

"How many vacation days do I get?" → [0.20, 0.45, -0.10, ...]
```

**Step 6 — Similarity Search**
```
Tool: ChromaDB

Compares question vector with all 400 stored vectors
→ Finds top 5 most similar chunks (those about "leave" and "vacation")
→ Returns:
    Chunk from page 12  →  similarity: 0.98
    Chunk from page 13  →  similarity: 0.97
    Chunk from page 15  →  similarity: 0.95
    Chunk from page 8   →  similarity: 0.88
    Chunk from page 9   →  similarity: 0.84
```

**Step 7 — Build the Prompt**
```
Assembles:
  System instructions (rules for the AI)
  + 5 retrieved chunk texts (actual content from your PDF)
  + recent conversation history
  + user's question

→ Full prompt: ~1500 tokens total
```

**Step 8 — LLM Generation**
```
Tool: Gemini 1.5 Flash API (Google)

Gemini receives the full prompt
→ Reads the 5 retrieved chunks carefully
→ Writes an answer grounded ONLY in those chunks
→ Takes ~1-3 seconds
```

**Step 9 — Display to User**
```
Tool: Streamlit

Shows:
  Answer: "According to the HR handbook, you are entitled to 20 days
           of annual leave per year. This applies to all full-time employees."

  Sources:
    📄 company_handbook.pdf | Page 12 | Relevance: 98%
    📄 company_handbook.pdf | Page 13 | Relevance: 97%
```

---

### 🗺️ Visual Architecture

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INDEXING PIPELINE (Runs ONCE per document upload)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  [PDF / DOCX / TXT file]
          │
          ▼
  [Document Loader]      pypdf / python-docx reads the file
          │
          ▼
  [Text Chunker]         Splits into 500-char overlapping pieces
          │
          ▼
  [Embedding Model]      sentence-transformers converts text → vectors
          │
          ▼
  [ChromaDB]             Stores vectors + text + metadata on disk


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUERY PIPELINE (Runs EVERY time user asks a question)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  [User Question]
          │
          ▼
  [Embedding Model]      Same model converts question → vector
          │
          ▼
  [ChromaDB Search]      Finds top-5 similar chunk vectors
          │
          ▼
  [Prompt Builder]       Combines instructions + chunks + history + question
          │
          ▼
  [Gemini API]           LLM reads context and writes grounded answer
          │
          ▼
  [Streamlit UI]         Shows answer + source citations to user
```

---

## 11. The Tools We Use & Why

### 🐍 Python
The programming language everything is written in. Industry standard for AI/ML work. We use Python 3.10 or 3.11.

---

### 🔗 LangChain
LangChain is a **framework** (a collection of ready-made tools) that makes building RAG systems much easier.

Instead of writing complex code to connect all pieces yourself, LangChain provides pre-built components:

```python
# Without LangChain: You'd write 50+ lines to split text intelligently
# With LangChain: One object does it all
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
```

Think of it like LEGO bricks — LangChain gives you the bricks, you just assemble them into your system.

---

### 🤗 sentence-transformers (all-MiniLM-L6-v2)
The embedding model. Converts text → vectors. Runs 100% locally on your computer.

- "MiniLM" = a smaller, faster version of a large model
- "L6" = 6 layers deep (the internal architecture)
- "v2" = version 2 (improved over v1)
- "all" = trained on diverse text data

Downloads once (~90MB), then works offline forever.

---

### 🗃️ ChromaDB
Our vector database. Stores embeddings and allows similarity search.

- **Persistent** = data saved to disk in a `chroma_db/` folder
- **Local** = runs on your machine, no internet needed
- **Easy** = minimal setup code needed

---

### 💎 Google Gemini API (gemini-1.5-flash)
The LLM that generates the final answers.

- **Flash** variant = fast and free (vs Pro which is slower but more powerful)
- **Free tier**: 15 requests per minute, 1 million tokens per day — more than enough for our use
- Requires an API key (free from Google AI Studio)

When your app sends a request to Gemini, it goes over the internet to Google's servers, runs the model, and returns the answer as text. This is why it requires an API key.

---

### 🎨 Streamlit
A Python library that turns Python scripts into web applications with almost no web development knowledge needed.

```python
# This is all it takes to create a text input in a web app:
user_input = st.text_input("Ask a question")
if st.button("Submit"):
    st.write("You asked:", user_input)
```

Streamlit auto-refreshes the page whenever code changes or the user interacts.

---

### 🔐 python-dotenv
Loads secret keys (like your Gemini API key) from a `.env` file into your Python code safely, so you never accidentally put secrets in your code.

```bash
# .env file (NEVER commit this to GitHub!)
GOOGLE_API_KEY=AIzaSy...your_key_here
```

```python
# In Python — reads from .env file automatically
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
```

---

### 📄 pypdf + python-docx
Libraries that extract raw text from document files.

- `pypdf` → reads PDF files page by page
- `python-docx` → reads Microsoft Word documents paragraph by paragraph

---

## 12. Advanced Architecture & Custom Features

To make DocuMind unique and perform at a production-grade level, we extended the standard RAG pipeline with several advanced custom systems. Below is an explanation of these features, the theory behind them, and how they are implemented in our project files.

### 🔌 A. Robust Native Document Ingestion (With Tables Support)
Standard chunking pipelines read document text as a single stream of raw strings. This creates two problems:
1. **Plain Text Crash on Windows**: Windows systems default to localized console encodings (e.g., `cp1252`), causing immediate runtime crashes when loaded documents contain raw UTF-8 or Latin-1 characters.
2. **Tabular Formatting Loss**: Word docs (`.docx`) containing structured tables are flattened into unreadable paragraphs, detaching headers from their row cells and corrupting semantic context.

#### 🛠️ Our Implementation: [document_loader.py](file:///F:/RAG%20model/core/document_loader.py)
* **Fallback Decoding Loops**: We added a robust multi-encoding try-except block. If `utf-8` decoding fails, the loader falls back to `latin-1` or `cp1252` encoding sequentially instead of throwing a terminal crash.
* **Native docx Table Ingestion**: We replaced generic tools with native `python-docx` parsing. The loader iterates through all paragraph texts AND extracts structural tables row-by-row.
* **Semantic Cell Serialization**: We serialize tables by joining cell fields with the pipe character (`|`), transforming tabular data into format-grounded context blocks:
  ```
  | Header 1 | Header 2 |
  | Row1Val1 | Row1Val2 |
  ```
  This preserves the grid structure, allowing the local embedding model and the LLM (Gemini) to retain semantic linkages between column headers and cell records.

---

### 🧮 B. ChromaDB Distance Metric to Cosine Similarity Correction
ChromaDB’s default distance metric is L2 Squared Distance ($L2^2$ or Euclidean Distance). When retriever scripts pull chunks, they output these raw L2 scores. However, a raw distance score like `0.345` is confusing to display in a user interface, and standard L2 distance varies based on embedding dimensions. 

#### 📐 The Mathematical Conversion
If our embedding model outputs normalized vectors (which we configured via HuggingFace's `normalize_embeddings=True`), the relationship between L2 distance and Cosine Similarity is defined by the algebraic formula:

$$\text{Cosine Similarity} = 1 - \frac{L2^2}{2}$$

#### 🛠️ Our Implementation: [retriever.py](file:///F:/RAG%20model/core/retriever.py)
In [retriever.py](file:///F:/RAG%20model/core/retriever.py), we intercept the query result distances returned by ChromaDB. For each retrieved chunk, we apply:
```python
cosine_similarity = 1.0 - (l2_distance**2 / 2.0)
relevance_score = max(0.0, min(1.0, cosine_similarity))
```
This maps raw geometric coordinates into a clean percentage relevance score (e.g., `92.4%`) displayed under "Sources" in our Streamlit UI.

---

### 🕸️ C. GraphRAG – Structural Knowledge Graph Concept Traversal
#### ❓ The Limitation of Vector RAG
Standard semantic vector databases search for chunks that are individually similar to the query. If a user asks a complex multi-hop question (e.g., *"How is Component A connected to Component C?"*), the vector database might only retrieve chunks about A and C separately, missing intermediate chunks that describe their interaction (Component B).

#### 🕸️ GraphRAG Solution with NetworkX
We built an in-memory **Knowledge Graph** using the `networkx` library to overlay structural relationships across all document chunks.

#### 🏗️ Graph Construction Rules
1. **Document Sequence Edges**: We connect consecutive chunks (e.g., `Chunk_1` $\rightarrow$ `Chunk_2` $\rightarrow$ `Chunk_3`) with a `type="sequential"` edge to preserve narrative flow and reading order.
2. **Concept Nodes & Semantic Edges**: We scan each chunk text using regular expressions to extract technical concepts, entities, and capitalized keywords (proper nouns). For each extracted concept, we create a `type="concept"` node.
3. **Concept Linking**: If `Chunk_A` and `Chunk_E` both mention the entity `ChromaDB`, we connect both chunk nodes to the `ChromaDB` concept node. This links two distant parts of the documents through a shared topic.

```mermaid
graph TD
    c1[Chunk 1] -->|sequential| c2[Chunk 2]
    c1 -->|contains| ent1(GraphRAG)
    c3[Chunk 5] -->|contains| ent1(GraphRAG)
    c2 -->|contains| ent2(NetworkX)
```

#### 🛠️ Our Implementation: [graph_store.py](file:///F:/RAG%20model/core/graph_store.py) & [app.py](file:///F:/RAG%20model/app.py)
* **Hybrid Context Expansion**: When a query runs:
  1. Standard vector search retrieves the top-K **seed chunks** (most similar to the query).
  2. The system traverses the NetworkX graph starting from these seed nodes up to `max_hops=1` neighbor.
  3. It collects adjacent chunks that share the same concepts or sequential order.
  4. It assigns these GraphRAG neighbors a relational score (e.g., `0.8 * average seed score`).
  5. The combined seed + neighbor chunks are supplied to Gemini, providing a much richer, connected context for answering multi-step reasoning questions.

---

## 13. Glossary

Quick reference for terms used throughout this project:

| Term | Simple Definition |
|------|-------------------|
| **LLM** | Large Language Model — AI that understands and generates text (e.g., Gemini, ChatGPT) |
| **RAG** | Retrieval-Augmented Generation — combining document search with LLM generation |
| **Embedding** | Converting text into a list of numbers that captures its meaning |
| **Vector** | A list of numbers (e.g., `[0.21, -0.54, 0.88, ...]`) representing meaning |
| **Vector Database** | A database that stores vectors and finds similar ones efficiently |
| **ChromaDB** | The vector database we use — runs locally, saves to disk |
| **Chunk** | A small piece of a document (typically ~500 characters) |
| **Chunking** | The process of splitting a large document into focused chunks |
| **Overlap** | Repeating some text between adjacent chunks to preserve context at boundaries |
| **Similarity Search** | Finding chunks whose meaning is closest to the query |
| **Cosine Similarity** | The math formula used to compare two vectors by measuring the angle between them |
| **Prompt** | The full text sent to an LLM — includes instructions + context + question |
| **Prompt Engineering** | Designing prompts carefully to get better, more reliable LLM outputs |
| **Context Window** | Maximum number of tokens an LLM can process at once |
| **Token** | The basic unit of text for LLMs — roughly 1 word or part of a long word |
| **Hallucination** | When an LLM confidently states something that is false or made up |
| **API** | Application Programming Interface — a way to use a service (like Gemini) over the internet |
| **API Key** | A secret password that authenticates your requests to an API service |
| **Sentence Transformers** | Python library that provides pre-trained embedding models |
| **all-MiniLM-L6-v2** | The specific embedding model we use — small, fast, free, runs locally |
| **LangChain** | A framework that provides ready-made tools to build RAG pipelines |
| **Streamlit** | A Python library to build web UIs without HTML/CSS/JavaScript knowledge |
| **python-dotenv** | Library to safely load environment variables (API keys) from a .env file |
| **Metadata** | Extra information attached to a document chunk — like source filename and page number |
| **Top-K** | How many chunks to retrieve — we use K=5 (the 5 most relevant chunks) |
| **Session State** | Streamlit's way to store data that persists between user interactions |
| **Persistent Storage** | Data that survives when the program restarts (ChromaDB saves to disk) |
| **Inference** | Running a trained AI model to get a prediction or output |
| **Knowledge Cutoff** | The date after which an LLM has no training data |
| **Semantic Search** | Finding results based on meaning rather than exact keyword matching |
| **Neural Network** | The mathematical structure inside an LLM that learns patterns from data |
| **Fine-tuning** | Re-training a model on new data (we do NOT do this — RAG is simpler and cheaper) |

---

## 🎓 Key Takeaways

Before you write a single line of code, make sure you truly understand these 5 things:

> **1. Embeddings are the heart of RAG.**
> Text → numbers that capture meaning. The same embedding model is used for both documents AND questions, so they can be compared on the same scale.

> **2. Chunking determines quality.**
> Too big = noisy retrieval. Too small = missing context. 500 characters with 50-char overlap is our sweet spot.

> **3. The LLM does not "know" your documents — you give it the relevant pages each time.**
> RAG is simply a smart way of deciding WHICH chunks to paste into the prompt before asking the LLM.

> **4. ChromaDB is a smart filing cabinet for numbers.**
> It stores number-lists (vectors) and efficiently finds the most similar ones when asked.

> **5. The prompt is the glue that holds everything together.**
> System instructions + retrieved chunks + conversation history + user question → sent together to Gemini → answer comes back.

---

*Once you feel comfortable with these concepts, you are ready to start coding.*
*The code is simply the implementation of everything explained above.*

---

## 14. Interview Questions & Model Answers

> These are real questions an interviewer can ask about this project. Study the answers and be ready to go deeper on any of them.

---

### CATEGORY A — RAG Fundamentals

---

**Q1. What is RAG and why is it better than using a plain LLM?**

RAG (Retrieval-Augmented Generation) is a technique where you retrieve relevant documents from an external knowledge base and inject them into the LLM's prompt before generating an answer. A plain LLM only knows what it was trained on — it cannot access your private documents, its knowledge has a cutoff date, and it can hallucinate. RAG fixes all three: it grounds the LLM's answer in actual retrieved text, it works on any private or real-time documents, and it reduces hallucination because the LLM is instructed to answer only from the provided context.

---

**Q2. Walk me through what happens from the moment a user uploads a PDF to the moment they get an answer.**

Two phases:
- **Indexing:** The PDF is loaded page by page using PyPDFLoader. Pages are split into ~500-character overlapping chunks using RecursiveCharacterTextSplitter. Each chunk is converted to a 384-dimensional vector using BAAI/bge-small-en-v1.5. Vectors are stored in ChromaDB on disk. A NetworkX Knowledge Graph is built linking chunks by sequence and shared entities.
- **Querying:** When the user asks a question, the question is also embedded into a vector. ChromaDB finds the top candidate chunks by L2 distance. BM25 keyword scores are computed over the same candidates. Both scores are fused (60/40 weighted). If GraphRAG is on, the graph is traversed from those seed chunks to pull in related chunks. All chunks are formatted into a prompt with source labels and sent to Gemini. Gemini returns a grounded answer with source citations.

---

**Q3. What is chunking and why do you chunk at 500 characters with 50-character overlap?**

Chunking splits a large document into small, focused pieces that can each be independently embedded and searched. If we embedded the entire document as one vector, all the specific details would average out into a vague blob of meaning and retrieval quality would drop to near zero. 500 characters is roughly 2-4 focused sentences — small enough for precise retrieval but large enough for the LLM to have meaningful context. The 50-character overlap repeats some text at chunk boundaries so that a sentence that falls at a boundary isn't split across two chunks losing its context.

---

**Q4. What is an embedding and what model do you use?**

An embedding is a numerical representation of text as a fixed-size vector of floating point numbers (384 numbers in our case). Semantically similar texts produce numerically similar vectors — the numbers don't have individual meaning, but the pattern across all 384 dimensions encodes meaning. We use `BAAI/bge-small-en-v1.5`, chosen over the more common `all-MiniLM-L6-v2` because it scores higher on the MTEB retrieval benchmark (62.7 vs 56.3) while maintaining the same vector dimensions and running fully locally.

---

**Q5. Why do you use the same embedding model for both documents and queries?**

Semantic search works by comparing the query vector to document chunk vectors. For this comparison to be meaningful, both must be embedded in the same vector space using the same model. If you used different models, the resulting vectors would be in different spaces and comparisons would be meaningless — like comparing temperatures in Celsius and Fahrenheit without converting.

---

### CATEGORY B — Hybrid Search & Retrieval

---

**Q6. What is Hybrid Search? Why not just use vector search alone?**

Hybrid search combines semantic vector search with BM25 keyword search. Vector search is excellent for finding paraphrased matches — a query about "vacation days" correctly matches a chunk about "annual leave policy". But it can fail on exact terms like proper names, IDs, or unique codes. BM25 is the opposite — it matches exact keywords precisely but fails on synonyms. By combining both (60% semantic + 40% BM25), we get the strengths of both and cover each other's blind spots. This is what production RAG systems at Notion, Elasticsearch, and Cohere actually use.

---

**Q7. Explain BM25. What does it stand for and how does it work?**

BM25 stands for "Best Match 25" — it's the 25th iteration of the Okapi BM scoring family from the 1990s. It scores a document against a query by considering three factors: (1) Term Frequency — how often query keywords appear in the document. (2) Inverse Document Frequency — how rare those keywords are across all documents (rare words are more informative). (3) Length normalization — penalizes very long documents where keywords appear frequently just because the document is long. The final score rewards documents where rare, query-specific keywords appear frequently in a focused chunk.

---

**Q8. Explain the L2 to Cosine similarity conversion formula you use. Why is `1 - distance` wrong?**

ChromaDB stores unit-normalized vectors and returns L2 (Euclidean) distances. For unit vectors, there's a precise algebraic relationship: `L2_distance² = 2 - 2 × cosine_similarity`. Rearranging gives: `cosine_similarity = 1 - (L2_distance² / 2)`. Simply using `1 - L2_distance` is wrong because L2 distance is not linearly related to cosine similarity. Example: a good match with L2_distance = 0.84 would incorrectly show as 16% using the wrong formula, but correctly shows as 64.7% using the right formula. The wrong formula severely undershoots relevance scores and makes the UI misleading.

---

**Q9. How do you choose the weights 60/40 for semantic vs BM25 in your hybrid score?**

The 60/40 split is a tunable hyperparameter in `settings.py`. We give more weight to semantic search (60%) because most user questions are natural language questions where semantic understanding matters more than exact keyword matching. For a document set heavy in IDs, codes, or technical abbreviations, you'd want to increase BM25 weight. The key insight is that these weights should be tuned empirically based on the type of documents and queries in your system.

---

**Q10. What is ChromaDB and how does it persist data?**

ChromaDB is an open-source vector database that runs locally on your machine — no external server needed. It stores vectors, the original text, and metadata (source filename, page number) together. It persists all data to a folder called `./chroma_db/` on disk. On application startup, `load_vector_store()` reads from this folder, restoring all indexed documents without requiring any re-processing. ChromaDB uses HNSW (Hierarchical Navigable Small World) indexing internally for efficient approximate nearest-neighbor search.

---

### CATEGORY C — GraphRAG & Knowledge Graph

---

**Q11. What is GraphRAG and why did you add it to a standard RAG system?**

GraphRAG augments standard vector retrieval with a Knowledge Graph. Standard RAG treats every chunk as an isolated island — it can't reason about how chunks relate to each other. If a user asks a multi-hop question (e.g., "How does ChromaDB interact with BM25?"), vector search might retrieve one chunk about ChromaDB and one about BM25, but miss the chunk that actually describes their interaction. GraphRAG adds a graph layer that captures relationships — chunks connected by shared concepts or sequential order. After vector retrieval returns seed chunks, we traverse the graph to find related neighbor chunks, providing the LLM with richer, connected context.

---

**Q12. Explain the structure of your Knowledge Graph — what are the nodes and edges?**

We have two types of nodes: **Chunk nodes** store the text, source, page, and index of each document chunk. **Entity nodes** represent key concepts or proper nouns extracted from chunk text (e.g., "ChromaDB", "BM25", "NetworkX"). We have two types of edges: **Conceptual edges** connect a chunk to every entity that appears in its text — so chunks sharing the same entity are indirectly linked through that entity. **Sequential edges** connect consecutive chunks from the same source document, preserving the original reading order and narrative flow.

---

**Q13. How do you extract entities from text? What are the limitations?**

We use a simple regex pattern: `re.findall(r'\b[A-Z][a-zA-Z0-9_\-\.\']+\b', text)`. This finds any word beginning with a capital letter, which captures proper nouns, acronyms, and technical terms like `ChromaDB`, `NetworkX`, `Gemini`. We then filter against a stop-entity list of common words that happen to be capitalized at sentence starts. The limitations are: (1) it misses lowercase technical terms, (2) it can pick up non-meaningful capitalized words, (3) it doesn't do true named entity recognition (NER) — a dedicated NER model like spaCy would be more accurate but adds complexity and compute cost that's not justified at this scale.

---

**Q14. How does the graph traversal work step by step?**

Starting from each seed chunk (identified by matching its content to a node ID in the graph):
1. Find all neighbors of the seed chunk node.
2. If a neighbor is an **entity node**, go one more hop to find all OTHER chunk nodes that also connect to that entity. Those chunks share a concept with the seed.
3. If a neighbor is a **chunk node** (connected by a sequential edge), add it directly — it's the adjacent chunk in the original document.
4. Union all discovered chunks into the result set.
5. Assign graph-discovered chunks a score of `0.80 × average(seed scores)`, slightly discounting them since they are context enrichment, not direct query matches.

---

**Q15. Why use NetworkX instead of a real graph database like Neo4j?**

For the scale of this project (hundreds to low thousands of chunks), NetworkX is the right choice: zero setup, no server, fast to build, fast to query, and the graph fits easily in RAM. Neo4j requires a running server, driver setup, and Cypher query language — that's significant infrastructure overhead for a portfolio project. The trade-off is that NetworkX doesn't persist to disk (we rebuild on startup) and wouldn't scale beyond ~100,000 nodes efficiently. If this were a production system with millions of documents, switching to Neo4j or Amazon Neptune would make sense.

---

**Q16. The graph is in memory and not persisted. Doesn't rebuilding it on every startup waste time?**

Not meaningfully. Building the graph means iterating chunks, extracting entities, and adding nodes/edges — all simple in-memory operations. For typical document sizes (a few hundred chunks), this takes under a second. We get all chunks from ChromaDB using `get_all_documents()` which is a simple disk read, and then build the graph. The total startup overhead is negligible. The benefit of not persisting is simplicity — we avoid graph serialization/deserialization complexity and always have a consistent graph that matches whatever is in ChromaDB.

---

### CATEGORY D — System Design & Architecture

---

**Q17. How does your system handle a Streamlit app restart — does the user have to re-upload documents?**

No. On startup, `_init_session()` calls `load_vector_store()` which reads the ChromaDB database from disk. It then calls `get_all_documents()` to retrieve all stored chunks and reconstructs the document list from their metadata. The Knowledge Graph is rebuilt from those chunks. So after a restart, all previously indexed documents are immediately available. Only chat history is lost (intentional — it's session-based). The user only needs to re-upload if they explicitly clicked "Reset All" which deletes the `chroma_db/` folder.

---

**Q18. How is your API key handled securely across local and cloud environments?**

Locally, the API key is stored in a `.env` file which is listed in `.gitignore` and never committed to GitHub. The `python-dotenv` library loads it into the environment. In production on Streamlit Cloud, the key is stored in Streamlit Secrets (an encrypted key-value store configured through the Streamlit dashboard). The code in `settings.py` has a priority chain: it first tries `os.getenv("GOOGLE_API_KEY")` (works locally and on any server with env vars set), then falls back to `st.secrets["GOOGLE_API_KEY"]` (Streamlit Cloud). This pattern works for both environments with the same code.

---

**Q19. What happens if you upload multiple documents — how are they stored together?**

Each document is processed independently: loaded, chunked, and embedded. Chunks from all documents are stored in the same ChromaDB collection (`documind_collection`). Each chunk's metadata contains its `source` filename and `page` number, so they remain distinguishable. The Knowledge Graph is rebuilt from ALL chunks across all documents — so cross-document entity links are possible (if document A and document B both mention "ChromaDB", those chunks are connected in the graph). The Streamlit sidebar tracks which files have been indexed by reading source names from ChromaDB metadata.

---

**Q20. How does multi-turn conversation work? How does the LLM remember the previous question?**

We store all conversation turns in `st.session_state.chat_history` as a list of `{role, content}` dicts. When generating each new answer, we pass the last 3 turns (6 messages) to `_format_history()` in `generator.py`. This formats them as "User: ..." and "DocuMind: ..." text blocks inserted into the prompt. Gemini reads this history and can resolve references like "it", "that", or "the previous policy" by looking at what was discussed. We cap at 3 turns to prevent the prompt from growing so large it exceeds the token limit.

---

**Q21. What is your confidence score and how is it computed?**

The confidence score is a purely mathematical measure of retrieval quality — it does NOT involve the LLM and does NOT measure whether the LLM's answer is correct. Formula: `confidence = 0.40 × top_chunk_score + 0.60 × mean(remaining_scores)`. The top retrieved chunk's hybrid score gets 40% weight (strongest signal for the answer). The average of remaining chunks gets 60% weight as a group (breadth of contextual coverage). A high confidence score means the vector + keyword retrieval found very relevant chunks. It's useful for debugging and logging but is not displayed in the UI.

---

### CATEGORY E — Code Quality & Design

---

**Q22. Why did you replace Docx2txtLoader with native python-docx?**

Docx2txtLoader had two problems: (1) It occasionally threw import errors in certain environments where `docx2txt` wasn't compatible. (2) More importantly, it completely destroys table structure — all cell text is concatenated into an undifferentiated string, making it impossible to understand which value belongs to which column. With native `python-docx`, we explicitly iterate paragraphs and tables. For each table row, we join cell texts with ` | ` to produce pipe-separated strings that preserve the row-column structure for semantic embedding.

---

**Q23. Why is your `settings.py` a flat config file and not a YAML or database config?**

For a project of this scale, a simple Python file is the simplest possible configuration mechanism — no parsing library needed, IDE autocomplete works, types are explicit, and it can contain conditional logic (like the API key priority chain). YAML would be appropriate if configs needed to be edited by non-developers or if the same config applied to multiple environments with different values. At production scale with many environments (dev/staging/prod), a proper secrets manager (AWS Secrets Manager, HashiCorp Vault) would replace the `.env` approach.

---

**Q24. How does `@st.cache_resource` help performance?**

`@st.cache_resource` caches the result of a function in Streamlit's session across all users and reruns. We use it for `_load_embedding_model()`. Without caching, every time a user interacts with the app (Streamlit reruns the entire script), the 90MB embedding model would be reloaded and re-initialized — taking 10-30 seconds. With `@st.cache_resource`, the model is loaded once and kept in memory for all subsequent interactions, making the app feel instantaneous. This is critical for user experience in any ML-powered Streamlit app.

---

**Q25. What does your `.gitignore` exclude and why?**

Key exclusions:
- `.env` — Contains the secret API key. Never commit credentials.
- `venv/` — Virtual environment with hundreds of MB of packages. Everyone installs their own from `requirements.txt`.
- `chroma_db/` — Local vector database. Would be hundreds of MB, changes constantly, and should be rebuilt from uploaded documents.
- `uploads/` — User-uploaded files which may be sensitive and change per session.
- `__pycache__/` — Python bytecode cache, machine-specific, regenerated automatically.
- `resume.tex`, `resume.txt` — Personal documents not meant for the public repo.

---

### CATEGORY F — Deep Technical Questions

---

**Q26. What is cosine similarity and why is it used for vector comparison?**

Cosine similarity measures the angle between two vectors, regardless of their magnitude. If two vectors point in the same direction (angle = 0°), cosine similarity = 1 (identical meaning). If they're perpendicular (angle = 90°), cosine similarity = 0 (unrelated). If opposite (angle = 180°), cosine similarity = -1. For text embeddings, the magnitude of a vector isn't meaningful (longer texts produce larger vectors), but the direction encodes meaning. Cosine similarity focuses purely on direction, making it ideal for semantic text comparison. Our BAAI model uses `normalize_embeddings=True` which makes all vectors unit-length (magnitude = 1), converting cosine similarity into a simple dot product.

---

**Q27. What is HNSW and how does ChromaDB do fast similarity search?**

HNSW (Hierarchical Navigable Small World) is a graph-based approximate nearest-neighbor algorithm. Instead of comparing a query vector to every stored vector (which would be O(n) and too slow at scale), HNSW builds a layered graph where each vector is connected to its closest neighbors. At query time, it starts at a random node in the highest layer and navigates the graph greedily — always moving to the neighbor closest to the query vector. It's approximate (might miss the true nearest neighbor) but extremely fast, with search time O(log n). ChromaDB uses HNSW internally, making it fast even with millions of vectors.

---

**Q28. How would you improve this system if you had more time?**

Several directions:
1. **Better entity extraction**: Replace regex with a proper NER model (spaCy) for more accurate entity identification.
2. **Graph persistence**: Serialize the NetworkX graph to disk (pickle or GraphML) to avoid rebuilding on startup.
3. **Re-ranking**: After hybrid retrieval, add a cross-encoder re-ranker model that scores query-chunk relevance more precisely (though at higher compute cost).
4. **Streaming responses**: Use Gemini's streaming API to show the answer being generated word by word, improving perceived responsiveness.
5. **Multi-vector indexing**: Store multiple embeddings per chunk (e.g., parent chunk + child chunks) for better precision-recall trade-off.
6. **Evaluation framework**: Add automated RAG evaluation using RAGAS library to measure faithfulness, answer relevancy, and context precision.

---

**Q29. What is temperature in an LLM and why did you set it to 0.1?**

Temperature is a parameter that controls the randomness of the LLM's output. Internally, LLMs generate a probability distribution over all possible next tokens. Temperature scales these probabilities: low temperature (near 0) makes the highest-probability token dominate (deterministic), high temperature (near 1 or above) flattens the distribution (more random). For a document Q&A system, we want the LLM to stay close to the retrieved context and not invent creative variations. Temperature 0.1 gives near-deterministic, grounded answers with just enough flexibility for natural phrasing.

---

**Q30. What are the limitations of your GraphRAG implementation?**

Several honest limitations:
1. **Simple entity extraction**: We use regex to find capitalized words. This can miss lowercase technical terms and pick up meaningless capitalized words at sentence starts. A proper NER model would be more accurate.
2. **In-memory only**: The graph isn't persisted to disk. If the app crashes during a very large indexing run, the graph is lost (though it can be rebuilt from ChromaDB).
3. **Flat hop traversal**: We do exactly 1 hop. For complex multi-step reasoning, you'd want dynamic hop depth based on query complexity.
4. **No graph-based ranking**: We assign a flat 0.8× discount to all graph neighbors. A more sophisticated system would rank neighbors by their graph distance or entity overlap count.
5. **Scale**: NetworkX works well up to ~100,000 nodes. For millions of document chunks, a dedicated graph database would be required.

---

### CATEGORY G — Behavioral / Situational

---

**Q31. Why did you build this project? What problem does it solve?**

*Model answer to adapt:* I built DocuMind to solve a real problem I faced as a student — I had large PDFs (textbooks, research papers, course notes) and no efficient way to search within them beyond Ctrl+F, which only finds exact keywords. I wanted to be able to ask natural language questions like "What is the proof of the CAP theorem?" and get the exact section from a 400-page textbook. Beyond solving a personal problem, it taught me the entire production ML pipeline — from document ingestion through vector embeddings, retrieval, prompt engineering, and LLM generation.

---

**Q32. What was the hardest bug you fixed in this project?**

*Model answer:* The hardest bug was the ChromaDB L2-to-cosine conversion error. The app was showing all sources as "16% relevant" even for very close matches. I initially used `1 - L2_distance` which seemed intuitive. After debugging, I realized ChromaDB returns L2 distance, not cosine distance. I derived the correct formula from the algebraic relationship between L2 distance and cosine similarity for unit-normalized vectors: `cosine_similarity = 1 - (L2²/2)`. After fixing it, a previously 16% match correctly showed as 64.7%. This taught me to never assume a library's distance metric without reading its documentation carefully.

---

**Q33. How does this project demonstrate production-readiness?**

1. **Robust error handling**: Encoding fallbacks for text files, try/except around all document loading and API calls.
2. **Separation of concerns**: Config, loaders, retrieval, generation, and UI are all separate modules with single responsibilities.
3. **No hardcoded secrets**: API keys via `.env` locally, Streamlit Secrets in production.
4. **Persistent storage**: ChromaDB on disk survives restarts.
5. **Automated testing**: `test_e2e.py` validates the entire pipeline without needing the Streamlit UI.
6. **CI/CD**: Auto-deployment from GitHub to Streamlit Cloud on every push.
7. **Configurable parameters**: All tunable values in `settings.py` — no magic numbers scattered in code.

---
