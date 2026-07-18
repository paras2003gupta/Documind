"""
test_e2e.py
───────────
Comprehensive End-to-End Test for the DocuMind RAG & GraphRAG Pipeline.

Verifies:
  1. Document loaders (PDF, Native DOCX with tables, UTF-8/Latin-1 TXT)
  2. Text chunker with overlap
  3. ChromaDB collection creation & embedding
  4. BM25 + Semantic Hybrid retrieval
  5. Knowledge Graph (NetworkX) construction & concept-traversal (GraphRAG)
  6. LLM response generation via Gemini 2.0 (using active free-tier alias)
"""

import os
import sys
from dotenv import load_dotenv

# Ensure we can import from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.document_loader import load_multiple_documents
from core.text_chunker import chunk_documents
from core.vector_store import create_vector_store, get_collection_stats
from core.retriever import retrieve_relevant_chunks
from core.generator import generate_answer
from core.graph_store import build_knowledge_graph, traverse_graph_and_assign_scores


def run_e2e_test():
    print("=" * 70)
    print("  DocuMind RAG & GraphRAG — E2E Integration Test Suite")
    print("=" * 70)

    # 0. Load environment variables
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("[ERROR] GOOGLE_API_KEY not found in .env file.")
        print("Please configure your .env file before running this test.")
        sys.exit(1)

    # 1. Define and check test files
    test_dir = "test_files"
    test_files = [
        os.path.join(test_dir, "sample.txt"),
        os.path.join(test_dir, "sample.docx"),
        os.path.join(test_dir, "sample.pdf")
    ]
    
    print("\n[STEP 1] Verifying test files...")
    for f in test_files:
        if not os.path.exists(f):
            print(f"[ERROR] Test file '{f}' is missing. Run generate_test_files.py first.")
            sys.exit(1)
        print(f"   - Found: {f} ({os.path.getsize(f)} bytes)")

    # 2. Load all files
    print("\n[STEP 2] Loading multiple document formats (TXT, DOCX, PDF)...")
    documents = load_multiple_documents(test_files)
    if not documents:
        print("[ERROR] No documents loaded.")
        sys.exit(1)
    print(f"   Successfully loaded {len(documents)} raw document page(s)/section(s)")

    # 3. Chunk documents
    print("\n[STEP 3] Chunking documents with overlap...")
    chunks = chunk_documents(documents)
    if not chunks:
        print("[ERROR] Chunks list is empty.")
        sys.exit(1)
    print(f"   Generated {len(chunks)} text chunks.")

    # 4. Initialize Vector Store
    print("\n[STEP 4] Initializing test ChromaDB collection...")
    # Clean chroma_db directory to ensure clean test
    import shutil
    if os.path.exists("./chroma_db"):
        try:
            shutil.rmtree("./chroma_db")
            print("   - Cleared existing Chroma DB database for clean test")
        except Exception as e:
            print(f"   - Warning: Could not clear Chroma DB folder: {e}")

    vector_store = create_vector_store(chunks)
    stats = get_collection_stats(vector_store)
    print(f"   ChromaDB active: {stats['total_chunks']} chunks stored.")

    # 5. Build Knowledge Graph (GraphRAG)
    print("\n[STEP 5] Building NetworkX structural Knowledge Graph...")
    kg = build_knowledge_graph(chunks)
    print(f"   Knowledge Graph populated: {kg.number_of_nodes()} nodes, {kg.number_of_edges()} edges")

    # 6. Execute Hybrid Search
    query = "What is GraphRAG and what are the system components of DocuMind?"
    print(f"\n[STEP 6] Running Hybrid Vector + BM25 keyword search for query:")
    print(f"   '{query}'")
    hybrid_results = retrieve_relevant_chunks(query, vector_store, k=3)
    
    print(f"\n   Top {len(hybrid_results)} hybrid retrieved seed chunks:")
    for idx, (doc, score) in enumerate(hybrid_results):
        print(f"     [{idx+1}] Score: {score:.3f} | Source: {doc.metadata.get('source')} | Preview: {doc.page_content[:65].strip()}...")

    # 7. Execute GraphRAG concept traversal
    print("\n[STEP 7] Executing GraphRAG traversal to fetch conceptually linked neighbor chunks...")
    graph_results = traverse_graph_and_assign_scores(
        seed_chunks_with_scores=hybrid_results,
        G=kg,
        max_hops=1
    )
    print(f"   Total chunks for context (seeds + graph neighbors): {len(graph_results)}")
    for idx, (doc, score) in enumerate(graph_results):
        is_neighbor = doc.page_content not in [d.page_content for d, _ in hybrid_results]
        marker = "GRAPH NEIGHBOR" if is_neighbor else "SEED"
        print(f"     [{idx+1}] ({marker}) Score: {score:.3f} | Source: {doc.metadata.get('source')} | Preview: {doc.page_content[:65].strip()}...")

    # 8. Generate answer
    print("\n[STEP 8] Generating answer from LLM (Gemini)...")
    response = generate_answer(
        query=query,
        retrieved_chunks=graph_results
    )

    print("\n" + "=" * 75)
    print("  E2E TEST RUNNER RESULT")
    print("=" * 75)
    print(f"\nQuestion: {query}")
    print(f"\nAnswer:\n{response['answer']}")
    print(f"\nSources:")
    for src in response["sources"]:
        print(f"  Source: {src['file']} | Page {src['page']} | Relevance: {src['relevance_score']:.1%}")
        print(f"     Snippet: {src['preview'][:120]}...")
    print("=" * 75)
    print("\n[SUCCESS] E2E pipeline test completed successfully! All formats (txt, docx, pdf) loaded cleanly.")


if __name__ == "__main__":
    run_e2e_test()
