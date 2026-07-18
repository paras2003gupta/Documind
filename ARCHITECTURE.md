# DocuMind - System Architecture Guide

> Read this file to fully understand how DocuMind works end-to-end, from a file upload to an AI-generated answer.
> Every module, every formula, every design decision is explained here.

---

## Table of Contents

1. Repository Layout
2. The Two Pipelines (Indexing & Querying)
3. Module Deep-Dives
4. The GraphRAG System - Deep Dive
5. All Scoring Formulas
6. Session State and Persistence
7. Deployment Architecture
8. Key Design Decisions and Trade-offs

---

## 1. Repository Layout

```
F:\RAG model\
|
|-- app.py                     <- Streamlit UI entry point (orchestrator)
|-- ARCHITECTURE.md            <- This file
|-- knowledge.md               <- Concept guide + interview Q&A
|
|-- core/
|   |-- document_loader.py     <- Reads PDF, DOCX, TXT into Documents
|   |-- text_chunker.py        <- Splits Documents into overlapping chunks
|   |-- vector_store.py        <- ChromaDB create/load/query interface
|   |-- retriever.py           <- Hybrid BM25 + Semantic search
|   |-- graph_store.py         <- NetworkX Knowledge Graph (GraphRAG)
|   +-- generator.py           <- Gemini LLM prompt builder + caller
|
|-- config/
|   +-- settings.py            <- All tunable parameters in one place
|
|-- utils/
|   +-- helpers.py             <- Utility functions
|
|-- chroma_db/                 <- Persisted ChromaDB vector database (disk)
|-- uploads/                   <- User-uploaded files saved here
|-- test_files/                <- Sample files for E2E testing
|
|-- test_e2e.py                <- End-to-end test runner
|-- requirements.txt           <- Python dependencies
|-- .env                       <- API key (NOT committed to Git)
+-- .gitignore                 <- Excludes .env, chroma_db/, venv/
```

---

## 2. The Two Pipelines

DocuMind has two distinct pipelines that run at different times.

### Pipeline 1: Indexing (runs once per document upload)

```
USER UPLOADS FILE
      |
      v
document_loader.py
  - Detects extension: .pdf / .docx / .txt
  - PDF:  PyPDFLoader -> one Document per page
  - DOCX: native python-docx -> paragraphs + table rows as pipe-separated text
  - TXT:  TextLoader -> UTF-8, fallback to latin-1
  - Returns: List[Document] each with page_content + metadata
      |
      v
text_chunker.py
  - RecursiveCharacterTextSplitter(chunk_size=500, overlap=50)
  - Splits each Document into focused, overlapping pieces
  - Returns: List[Document] (chunks, not full pages)
      |
      v
vector_store.py -> create_vector_store()
  - Loads BAAI/bge-small-en-v1.5 embedding model (local, ~90MB)
  - Converts each chunk text -> 384-dimensional float vector
  - Stores: vectors + text + metadata in ChromaDB (saved to ./chroma_db/)
      |
      v
graph_store.py -> build_knowledge_graph()
  - Creates chunk_node for each chunk
  - Extracts entities via regex: capitalized words, acronyms
  - Creates entity_node for each unique entity
  - Adds edges: chunk <-> entity (conceptual link)
  - Adds edges: chunk_i -> chunk_i+1 (sequential link, same source)
  - Returns: nx.Graph stored in st.session_state.knowledge_graph

RESULT: ChromaDB on disk + NetworkX graph in RAM
```

### Pipeline 2: Querying (runs every time a user asks a question)

```
USER TYPES QUESTION
      |
      v
retriever.py -> retrieve_relevant_chunks()

  STEP A: Semantic Search (ChromaDB)
  - Embed query using BAAI/bge-small-en-v1.5 -> 384-dim query vector
  - ChromaDB finds k*2 candidate chunks by L2 distance
  - Convert: cosine_similarity = 1 - (L2_distance^2 / 2)

  STEP B: BM25 Keyword Search
  - Build BM25Okapi index over the same k*2 candidates
  - Score each candidate against raw query tokens
  - Normalize scores to [0, 1]

  STEP C: Weighted Fusion
  - hybrid_score = 0.60 * cosine_similarity + 0.40 * bm25_score
  - Re-rank all candidates by hybrid_score
  - Return top-K as [(Document, hybrid_score), ...]
      |
      v
graph_store.py -> traverse_graph_and_assign_scores()  [if GraphRAG enabled]
  - Match seed chunk content to their node IDs in the NetworkX graph
  - For each seed node, explore 1-hop neighbors:
      -> Entity neighbors: find other chunks sharing the same entity
      -> Chunk neighbors:  find sequentially adjacent chunks
  - Assign graph neighbor score = 0.8 * average(seed_scores)
  - Return: seeds + new neighbors as [(Document, score), ...]
      |
      v
generator.py -> generate_answer()
  - Build structured prompt:
      [SYSTEM_PROMPT: strict grounding rules]
      [DOCUMENT CONTEXT: chunks labeled with source + relevance]
      [CONVERSATION HISTORY: last 3 turns]
      [CURRENT QUESTION]
  - Call Gemini API (gemini-flash-lite-latest, temperature=0.1)
  - Compute confidence score (pure math, no LLM)
  - Return: {answer, sources, confidence}
      |
      v
app.py renders:
  - Answer text in chat bubble
  - Source citations: filename, page, relevance %
  - Appends to st.session_state.chat_history
```

---

## 3. Module Deep-Dives

### A. document_loader.py - File Ingestion

**Core job:** Convert any supported file into List[LangChain Document].

A Document is a container:
```python
Document(
    page_content = "The leave policy allows 20 days per year...",
    metadata     = {"source": "hr_manual.pdf", "page": 7}
)
```

**Loaders by format:**

| Format | Library | Key Behaviour |
|--------|---------|---------------|
| .pdf | PyPDFLoader | One Document per page; page number in metadata |
| .txt | TextLoader | Try UTF-8 first, fall back to latin-1 (Windows CP1252 safety) |
| .docx | Native python-docx | Paragraphs + table rows; cells joined with pipe `|` |

**Why we replaced Docx2txtLoader with native python-docx:**

Docx2txtLoader flattens tables:
```
Table: Name | Score | Grade
Docx2txtLoader output: "Name Score Grade Alice 95 A Bob 82 B"
                       <- WHO got which score? UNKNOWN.

Native python-docx output:
  "Name | Score | Grade"
  "Alice | 95 | A"
  "Bob | 82 | B"
                       <- Column-row relationship PRESERVED.
```

---

### B. text_chunker.py - Splitting Text

**Splitter:** RecursiveCharacterTextSplitter from LangChain.

```python
chunk_size    = 500   # characters per chunk (~2-4 sentences)
chunk_overlap = 50    # overlap at boundaries
```

**Why Recursive?** Tries to split at natural boundaries in order:
1. Paragraph breaks (\n\n) - preferred
2. Line breaks (\n)
3. Sentence ends (". ")
4. Word spaces (" ")
5. Characters (last resort)

**Why 500 chars?**
- Too large (1000+): vectors average out, retrieval quality drops
- Too small (100): LLM gets fragmented, context-poor chunks
- 500 = sweet spot for most document types

**Why overlap?**
```
Without overlap:
  Chunk 1: "Leave policy allows 20 days. Applications must"
  Chunk 2: "be submitted 14 days in advance."
           <- Chunk 2 makes no sense alone!

With 50-char overlap:
  Chunk 1: "Leave policy allows 20 days. Applications must be"
  Chunk 2: "Applications must be submitted 14 days in advance."
           <- Now Chunk 2 is self-contained and searchable.
```

---

### C. vector_store.py - ChromaDB Interface

**Embedding model:** BAAI/bge-small-en-v1.5

Why this over all-MiniLM-L6-v2?
- MTEB benchmark: BGE scores 62.7 vs MiniLM 56.3
- Both produce 384-dimensional vectors
- BGE is specifically fine-tuned for retrieval tasks
- Runs fully locally after one-time ~90MB download

**ChromaDB persistence flow:**
```
First run:  create_vector_store()  -> writes to ./chroma_db/ on disk
Next run:   load_vector_store()    -> reads from disk, no re-processing
```

**get_all_documents() - our custom addition:**
ChromaDB's .get() method returns all stored documents without any query.
We use this to rebuild the NetworkX graph on startup:
```python
all_docs = get_all_documents(vector_store)
kg = build_knowledge_graph(all_docs)
```

---

### D. retriever.py - Hybrid Search

**Why hybrid?**

| Method | Strength | Weakness |
|--------|----------|----------|
| Semantic (vectors) | Understands meaning, synonyms | Weak on exact codes/IDs/names |
| BM25 (keywords) | Exact keyword matching | Fails on paraphrases/synonyms |
| Hybrid | Both strengths | Slightly more compute |

**BM25 Explained:**
BM25 (Best Match 25) asks four questions per candidate chunk:
1. Do query keywords appear in this chunk? (presence)
2. How often? (term frequency - TF)
3. How rare are these words across all chunks? (inverse document frequency - IDF)
4. Is this chunk abnormally long? (length normalization penalty)

Rare keywords that appear frequently in a chunk = high BM25 score.

**The L2-to-Cosine correction - the most important formula:**

ChromaDB stores unit-normalized vectors and returns L2 distances.
Algebraic relationship for unit vectors:

```
||u - v||^2 = ||u||^2 + ||v||^2 - 2*(u.v)
            = 1 + 1 - 2*cosine_similarity    (unit vectors: ||u||=||v||=1)
            = 2 - 2*cosine_similarity

Therefore:
cosine_similarity = 1 - (L2_distance^2 / 2)
```

Why not 1 - L2_distance?
```
L2_distance = 0.84  (a good match)
Wrong:   1 - 0.84            = 0.16 = 16%   WRONG
Correct: 1 - (0.84^2 / 2)   = 0.647 = 64.7% CORRECT
```

**Fusion formula:**
```
hybrid_score = 0.60 * cosine_similarity + 0.40 * bm25_normalized
```

---

### E. graph_store.py - GraphRAG Knowledge Graph

**Core concept:** A graph is a network of nodes connected by edges.

**Node types:**

```python
# Type 1: Chunk node
{
    "type": "chunk",
    "content": "ChromaDB is a vector database...",
    "source": "report.pdf",
    "page": 3,
    "index": 0
}

# Type 2: Entity node
{"type": "entity"}   # node id IS the entity name e.g. "ChromaDB"
```

**Edge types:**

```python
# Conceptual edge: chunk contains entity
G.add_edge("chunk_0", "ChromaDB")   # chunk_0 mentions ChromaDB
G.add_edge("chunk_5", "ChromaDB")   # chunk_5 also mentions ChromaDB
# -> chunk_0 and chunk_5 are now indirectly linked through ChromaDB

# Sequential edge: adjacent chunks from same document
G.add_edge("chunk_0", "chunk_1", relationship="sequential")
```

**Entity extraction (regex):**
```python
re.findall(r'\b[A-Z][a-zA-Z0-9_\-\.\']+\b', text)
# Finds: ChromaDB, BM25, NetworkX, Gemini, DocuMind, LangChain etc.
# Filtered against a stop-entity list to remove generic words
```

**Graph visualization (simplified):**

```
  "ChromaDB" (entity)
      |          |
   chunk_0    chunk_5
      |
  [sequential]
      |
   chunk_1
      |
  [sequential]
      |
   chunk_2 --- "NetworkX" (entity)
                      |
                   chunk_7
```

If vector search returns chunk_0 and chunk_7 as seeds:
- From chunk_0: traverse to chunk_1 (sequential), chunk_5 (shares ChromaDB)
- From chunk_7: traverse to chunk_2 (shares NetworkX)
- Final context: 5 chunks instead of 2!

**Traversal algorithm:**

```python
for start_node in seed_node_ids:
    for neighbor in G.neighbors(start_node):
        if G.nodes[neighbor]["type"] == "entity":
            # Go two hops: entity -> all other chunks mentioning same entity
            for entity_neighbor in G.neighbors(neighbor):
                if type == "chunk":
                    add to results
        elif G.nodes[neighbor]["type"] == "chunk":
            # Direct chunk neighbor (sequential edge)
            add to results
```

**Score for graph neighbors:**
```python
neighbor_score = 0.8 * average(seed_hybrid_scores)
# Slightly discounted: they are context enrichment, not direct query matches
```

---

### F. generator.py - LLM Answer Generation

**Prompt structure:**
```
[SYSTEM PROMPT]
You are DocuMind. Answer ONLY from the provided context.
Do not use outside knowledge. Cite source pages. If not found, say so.

[DOCUMENT CONTEXT]
[Source 1: report.pdf | Page: 3 | Relevance: 87%]
<chunk text here>

---

[Source 2: notes.docx | Page: 1 | Relevance: 71%]
<chunk text here>

[CONVERSATION HISTORY]
User: What is RAG?
DocuMind: RAG stands for Retrieval-Augmented Generation...

[CURRENT QUESTION]
What are the benefits of ChromaDB?

[YOUR ANSWER]
```

**Temperature = 0.1:**
- 0.0 = fully deterministic (same answer always)
- 1.0 = highly creative (may drift from context)
- 0.1 = near-deterministic, slightly flexible phrasing

For a grounded factual QA system, 0.1 keeps Gemini close to the provided text.

**Confidence score (no LLM involved):**
```python
top_score  = chunks[0].score          # strongest retrieved chunk
rest_avg   = mean(chunks[1:].scores)  # average of remaining
confidence = 0.40 * top_score + 0.60 * rest_avg
# Top chunk: 40% weight (primary signal)
# Rest pool: 60% weight as average (breadth of coverage)
```

**Chat history management:**
Only the last 3 turns (6 messages) are included to avoid token limit explosion.

---

### G. app.py - Streamlit Frontend (Orchestrator)

**Session state on startup:**
```python
_init_session()
  -> load_vector_store()         # restore ChromaDB from disk
  -> get_all_documents(vs)       # get all chunks
  -> build_knowledge_graph(docs) # rebuild NetworkX graph in RAM
  -> st.session_state.knowledge_graph = kg
```

**Key session state vars:**
```python
st.session_state.vector_store     # ChromaDB instance
st.session_state.knowledge_graph  # NetworkX Graph (in RAM)
st.session_state.documents_loaded # List of indexed filenames
st.session_state.total_chunks     # Chunk count from ChromaDB
st.session_state.chat_history     # [{role, content, sources, confidence}]
```

**Sidebar widgets:**
- File uploader: PDF, DOCX, TXT (multiple files)
- Process & Index button
- Top-K slider: 1-10 (default 5)
- GraphRAG toggle: on/off (default on)
- Clear Chat / Reset All buttons
- Stats: documents, chunks, questions

---

### H. config/settings.py - Central Configuration

```python
LLM_MODEL         = "gemini-flash-lite-latest"
LLM_TEMPERATURE   = 0.1
MAX_OUTPUT_TOKENS = 1024

EMBEDDING_MODEL   = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 50

TOP_K_RESULTS     = 5
SEMANTIC_WEIGHT   = 0.60
BM25_WEIGHT       = 0.40

CHROMA_DB_PATH    = "./chroma_db"
COLLECTION_NAME   = "documind_collection"
```

**API key resolution order:**
```
1. os.getenv("GOOGLE_API_KEY")  <- .env file (local dev)
2. st.secrets["GOOGLE_API_KEY"] <- Streamlit Cloud secrets (production)
```

---

## 4. The GraphRAG System - Deep Dive

### The core problem with Vector-only RAG

Vector search finds chunks semantically similar to the query, but treats every chunk as an isolated island. It cannot reason about how chunks relate to each other.

**Example failure:**
```
Document chunks:
  C1: "ChromaDB is a vector database for storing embeddings."
  C2: "BM25 is a keyword-matching algorithm."
  C3: "Hybrid search combines BM25 and semantic search."
  C4: "ChromaDB persists the hybrid retrieval results to disk."

Query: "How does ChromaDB relate to BM25?"

Vector search returns: C1 (ChromaDB), C2 (BM25)
MISSED: C3 and C4 which contain the actual relationship!
```

### How GraphRAG fixes this

```
Vector search seeds: [C1, C2]

GraphRAG traversal:
  C1 -> entity "ChromaDB" -> C4 (also mentions ChromaDB) -> ADD C4
  C2 -> entity "BM25"     -> C3 (also mentions BM25)     -> ADD C3

Final context: [C1, C2, C3, C4] - complete picture!
Gemini can now accurately answer the relationship question.
```

### NetworkX - what it is

networkx is a Python library for creating and analyzing graphs.

```python
import networkx as nx

G = nx.Graph()                       # Create undirected graph
G.add_node("chunk_0", type="chunk")  # Add a chunk node
G.add_node("ChromaDB", type="entity")# Add entity node
G.add_edge("chunk_0", "ChromaDB")    # Connect them

# Traversal
for neighbor in G.neighbors("chunk_0"):
    print(neighbor)   # -> "ChromaDB", "chunk_1" etc.
```

The graph is in-memory only. It is rebuilt from ChromaDB on every app startup - takes less than 1 second for typical document sizes.

### Why not Neo4j or ArangoDB?

- NetworkX: zero setup, runs in RAM, perfect for hundreds-thousands of chunks, no server needed
- Neo4j: needs a running server, Cypher query language, significant infrastructure overhead
- At 10,000+ chunks, switching to Neo4j would make sense. For this scale, NetworkX is correct.

---

## 5. All Scoring Formulas

### Formula 1: Cosine Similarity from L2 Distance
```
cosine_similarity = 1 - (L2_distance^2 / 2)

Derived from: L2^2 = 2 - 2*cos for unit vectors
Range: 0.0 (no match) to 1.0 (perfect match)
```

### Formula 2: Hybrid Retrieval Score
```
hybrid_score = 0.60 * cosine_similarity
             + 0.40 * bm25_normalized_score

Weights configurable in settings.py
Range: 0.0 to 1.0
```

### Formula 3: GraphRAG Neighbor Score
```
neighbor_score = 0.80 * average(seed_hybrid_scores)

Graph-retrieved chunks are discounted slightly vs vector-retrieved seeds.
```

### Formula 4: Confidence Score
```
confidence = 0.40 * top_chunk_score
           + 0.60 * mean(remaining_chunk_scores)

Top chunk: 40% (primary answer source)
Rest pool: 60% (breadth of evidence)
Range: 0.0 to 1.0
NOTE: Stored internally for logging; NOT displayed in the UI.
```

---

## 6. Session State and Persistence

| Data | Where Stored | Survives App Restart? | Notes |
|------|-------------|----------------------|-------|
| Uploaded files | ./uploads/ | YES | Saved to disk immediately |
| Vector embeddings | ./chroma_db/ | YES | ChromaDB persists to disk |
| Document names | Reconstructed from ChromaDB metadata | YES | Via get_all_documents() |
| Chunk count | ChromaDB collection.count() | YES | Read on startup |
| Knowledge Graph | st.session_state (RAM) | NO | Rebuilt from ChromaDB on startup |
| Chat history | st.session_state (RAM) | NO | Intentional: fresh session each time |

**Startup restoration sequence:**
```python
vs = load_vector_store()           # read ChromaDB from disk
all_docs = get_all_documents(vs)   # get all chunks
loaded_docs = {doc.metadata["source"] for doc in all_docs}
kg = build_knowledge_graph(all_docs)  # rebuild graph

st.session_state.vector_store     = vs
st.session_state.documents_loaded = list(loaded_docs)
st.session_state.knowledge_graph  = kg
st.session_state.total_chunks     = len(all_docs)
```

---

## 7. Deployment Architecture

### Local Development

```
User Browser
     |
     v
http://localhost:8501
     |
     v
Streamlit (app.py running on local machine)
     |
     |------> ChromaDB (./chroma_db/ on local disk) [PERSISTS between restarts]
     |
     |------> BAAI/bge-small-en-v1.5 (loaded in RAM) [~90MB, no internet needed]
     |
     +------> Gemini API (internet required + GOOGLE_API_KEY in .env)
```

### Streamlit Cloud (Production)

```
User Browser
     |
     v
https://paras1009doc.streamlit.app/
     |
     v
Streamlit Cloud Container (Linux, Python 3.11)
  - Reads code from github.com/paras2003gupta/Documind
  - GOOGLE_API_KEY from st.secrets (configured in Cloud dashboard)
     |
     |------> ChromaDB (ephemeral container disk)
     |        LOST when container restarts
     |        Users must re-upload documents each session
     |
     |------> BAAI/bge-small-en-v1.5 (downloaded on first run, cached)
     |
     +------> Gemini API (st.secrets["GOOGLE_API_KEY"])
```

### Auto-Deployment (GitHub -> Streamlit Cloud)

```
git push origin main
     |
     v
GitHub repository updated
     | (webhook)
     v
Streamlit Cloud detects new commit
     |
     v
Pulls latest code from main branch
     | (if requirements.txt changed)
     v
Rebuilds Python environment (pip install)
     |
     v
Restarts app.py
     |
     v
Live app updated in ~30-60 seconds
```

---

## 8. Key Design Decisions and Trade-offs

| Decision | Choice | Reason | Trade-off |
|----------|--------|--------|-----------|
| Embedding model | BAAI/bge-small-en-v1.5 | MTEB score 62.7 vs MiniLM 56.3; retrieval-tuned | Slightly larger download |
| Vector DB | ChromaDB | Free, local, persistent, zero server setup | Does not scale beyond ~1M docs |
| LLM | Gemini Flash Lite | Free tier: 15 req/min, 1M tokens/day | Less capable than Pro |
| Retrieval | Hybrid BM25 + Semantic | Covers semantic and keyword search gaps | Slightly more compute |
| Knowledge Graph | In-memory NetworkX | Zero setup, rebuilds in <1s, no server | Not persisted; not scalable to millions |
| Graph DB | NOT Neo4j/ArangoDB | Overkill for portfolio scale | Would need server if scaling |
| Chunk size | 500 chars, 50 overlap | Balances context richness vs precision | May split long reasoning chains |
| LLM temperature | 0.1 | Near-deterministic, grounded answers | Less creative sentence variation |
| DOCX parsing | Native python-docx | Table structure preserved | More code than one-liner loaders |
| Chat history | Last 3 turns only | Prevents token limit explosion | Loses very distant conversation context |
| Confidence scoring | Math-based (not LLM) | Deterministic, free, no extra API call | Does not measure answer correctness |
| Deployment | Streamlit Cloud | Free, auto-syncs from GitHub push | Ephemeral storage (no persisted ChromaDB) |