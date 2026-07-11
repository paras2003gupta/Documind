# 🧠 DocuMind – Complete Knowledge Base
### Everything You Need to Understand Before Building a RAG System
> Written for someone with **zero prior knowledge**. Read top to bottom. No skipping.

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
12. [Glossary – Quick Reference](#12-glossary)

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
YOU UPLOAD A PDF
      │
      ▼
System reads every page and breaks it into small pieces
      │
      ▼
Each piece gets converted into a list of numbers (a "vector")
      │
      ▼
All numbers stored in a special database
      │
      ▼
YOU ASK A QUESTION
      │
      ▼
Your question also becomes a list of numbers
      │
      ▼
System finds the pieces that have similar numbers (= similar meaning)
      │
      ▼
Those pieces + your question are sent to an AI (Gemini)
      │
      ▼
AI reads the pieces and writes you an answer
      │
      ▼
YOU GET AN ANSWER + WHICH PAGE IT CAME FROM
```

Every step in this map is a concept we will explain below.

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

## 12. Glossary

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
