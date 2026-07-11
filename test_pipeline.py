"""
test_pipeline.py
─────────────────
End-to-end test of the DocuMind RAG pipeline WITHOUT the Streamlit UI.

Run this first after installing dependencies to verify everything works:
  python test_pipeline.py

What it does:
  1. Creates a sample text file with AI/RAG content
  2. Loads, chunks, and embeds that file
  3. Stores vectors in ChromaDB
  4. Runs a test query
  5. Generates an answer via Gemini
  6. Prints the full result

If this script succeeds, your pipeline is working correctly.
"""

import os
import sys

# Ensure we can import from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.document_loader import load_document
from core.text_chunker import chunk_documents
from core.vector_store import create_vector_store
from core.retriever import retrieve_relevant_chunks
from core.generator import generate_answer


SAMPLE_CONTENT = """
Artificial Intelligence and Machine Learning

Artificial Intelligence (AI) is the simulation of human intelligence processes by computer systems.
These processes include learning (the acquisition of information and rules for using the information),
reasoning (using rules to reach approximate or definite conclusions), and self-correction.

Machine Learning is a subset of AI that provides systems the ability to automatically learn and
improve from experience without being explicitly programmed. Machine learning focuses on the
development of computer programs that can access data and use it to learn for themselves.

Deep Learning and Neural Networks

Deep learning is a subset of machine learning that uses neural networks with many layers (hence "deep").
It has revolutionized fields like image recognition, natural language processing, and speech recognition.
Neural networks are inspired by the human brain and consist of layers of interconnected nodes.

Retrieval-Augmented Generation (RAG)

RAG is a technique that combines a retrieval system with a language model to produce better answers.
Instead of relying solely on the LLM's training data (which can be outdated or incomplete),
RAG retrieves relevant documents from an external knowledge base and provides them as context.

The RAG process has two main phases:
1. Indexing: Documents are chunked, embedded into vectors, and stored in a vector database.
2. Querying: A user's question is embedded, similar chunks are retrieved, and an LLM generates the answer.

Benefits of RAG:
- Reduces hallucination by grounding answers in real documents
- Allows the system to answer about private or recent information
- Provides source citations so users can verify answers
- Does not require expensive model fine-tuning

Vector Databases

A vector database stores embedding vectors and allows fast similarity search.
ChromaDB is a popular open-source vector database that runs locally.
It uses cosine similarity to find the most semantically similar vectors to a query.
FAISS (Facebook AI Similarity Search) is another popular option that is extremely fast.

Embeddings

An embedding is a numerical representation of text as a vector of floating point numbers.
Semantically similar texts produce similar embedding vectors.
The all-MiniLM-L6-v2 model from sentence-transformers produces 384-dimensional embeddings.
It is free, fast, and runs entirely on your local machine without any API calls.

Streamlit

Streamlit is an open-source Python library that makes it easy to create web applications
for machine learning and data science projects. With just a few lines of Python code,
you can build interactive UIs with sliders, file uploaders, chat interfaces, and charts.
"""


def test_full_pipeline():
    """Run the complete RAG pipeline end-to-end and print results."""

    print("=" * 60)
    print("  DocuMind RAG Pipeline — End-to-End Test")
    print("=" * 60)

    # ── Step 1: Create sample document ──────────────────────
    print("\n📝 STEP 1: Creating sample document...")
    sample_path = "sample_test.txt"
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_CONTENT)
    print(f"   Created '{sample_path}'")

    # ── Step 2: Load document ────────────────────────────────
    print("\n📄 STEP 2: Loading document...")
    documents = load_document(sample_path)

    # ── Step 3: Chunk document ───────────────────────────────
    print("\n✂️  STEP 3: Chunking document...")
    chunks = chunk_documents(documents)

    # ── Step 4: Create vector store ─────────────────────────
    print("\n🧮 STEP 4: Embedding chunks & creating vector store...")
    vector_store = create_vector_store(chunks)

    # ── Step 5: Retrieve relevant chunks ────────────────────
    query = "What is RAG and what are its benefits?"
    print(f"\n🔍 STEP 5: Retrieving relevant chunks for query:")
    print(f"   '{query}'")
    results = retrieve_relevant_chunks(query, vector_store, k=3)

    # ── Step 6: Generate answer ──────────────────────────────
    print("\n🤖 STEP 6: Generating answer via Gemini...")
    response = generate_answer(query, results)

    # ── Results ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RESULT")
    print("=" * 60)
    print(f"\nQuestion: {query}")
    print(f"\nAnswer:\n{response['answer']}")
    print(f"\nSources:")
    for src in response["sources"]:
        print(f"  📄 {src['file']} | Page {src['page']} | Relevance: {src['relevance_score']:.1%}")
        print(f"     Preview: {src['preview'][:100]}...")

    # ── Cleanup ──────────────────────────────────────────────
    if os.path.exists(sample_path):
        os.remove(sample_path)
    print("\n✅ Pipeline test complete! Everything is working correctly.")
    print("   You can now run: streamlit run app.py")


if __name__ == "__main__":
    test_full_pipeline()
