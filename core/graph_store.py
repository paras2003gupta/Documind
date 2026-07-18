"""
core/graph_store.py
───────────────────
Builds and queries a structural Knowledge Graph over document chunks using NetworkX.

This is a lightweight GraphRAG implementation:
  1. Nodes represent Chunks (structural) and extracted Entities (concepts).
  2. Edges represent:
     - Sequential transitions: Chunk(i) -> Chunk(i+1) to preserve document flow.
     - Entity association: Chunk -> Entity if the entity appears in the chunk.
  3. Retrieval starts with vector search seeds, traverses the graph to find
     linked chunks via shared entities, and includes them in the context.
"""

import re
from typing import List, Set, Dict, Any
import networkx as nx
from langchain.schema import Document

# Simple list of common nouns/stop words to skip when extracting entities
STOP_ENTITIES = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with",
    "by", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "from", "up", "down", "in", "out", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
}


def _extract_entities(text: str) -> Set[str]:
    """
    Extract key entities (proper nouns and technical terms) from text.
    Uses regex to find capitalized phrases or acronyms.
    """
    # Find words starting with capital letters, or all-caps acronyms (2+ letters)
    candidates = re.findall(r'\b[A-Z][a-zA-Z0-9_\-\.\']+\b', text)
    
    entities = set()
    for cand in candidates:
        cand_clean = cand.strip(".,'\"()[]{}").lower()
        if len(cand_clean) > 2 and cand_clean not in STOP_ENTITIES:
            entities.add(cand.strip(".,'\"()[]{}"))
            
    # Also extract numbers or dates that could be important
    numbers = re.findall(r'\b\d{4}\b', text) # e.g. years
    for num in numbers:
        entities.add(num)
        
    return entities


def build_knowledge_graph(chunks: List[Document]) -> nx.Graph:
    """
    Build a NetworkX Graph from document chunks.
    
    Links:
      - Sequential: Chunk_i -> Chunk_i+1 (if from the same source document).
      - Conceptual: Chunk_i -> Entity_j (if entity exists in Chunk_i).
    """
    G = nx.Graph()
    
    # 1. Add chunks and extract entities
    for i, chunk in enumerate(chunks):
        chunk_id = f"chunk_{i}"
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 1)
        
        G.add_node(
            chunk_id,
            type="chunk",
            content=chunk.page_content,
            source=source,
            page=page,
            index=i
        )
        
        # Extract entities and link to this chunk
        entities = _extract_entities(chunk.page_content)
        for entity in entities:
            # Add entity node if not exists
            if not G.has_node(entity):
                G.add_node(entity, type="entity")
            # Link chunk to entity
            G.add_edge(chunk_id, entity)
            
    # 2. Add sequential edges for adjacent chunks within the same document
    for i in range(len(chunks) - 1):
        c1 = chunks[i]
        c2 = chunks[i+1]
        if c1.metadata.get("source") == c2.metadata.get("source"):
            G.add_edge(f"chunk_{i}", f"chunk_{i+1}", relationship="sequential")
            
    print(f"[INFO] Knowledge Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def traverse_graph_context(
    seed_chunks: List[Document],
    G: nx.Graph,
    max_hops: int = 1
) -> List[Document]:
    """
    Starting from seed chunks (from vector search), traverse the graph
    to find highly-connected neighbour chunks.
    
    Returns a list of unique chunks (seeds + retrieved neighbors).
    """
    if G is None or G.number_of_nodes() == 0:
        return seed_chunks
        
    # Map seed chunk content to their node IDs in the graph
    seed_node_ids = []
    content_to_id = {G.nodes[n].get("content"): n for n in G.nodes if G.nodes[n].get("type") == "chunk"}
    
    for seed in seed_chunks:
        nid = content_to_id.get(seed.page_content)
        if nid:
            seed_node_ids.append(nid)
            
    # If no seeds are found in the graph, return vectors search seeds
    if not seed_node_ids:
        return seed_chunks
        
    # Traverse to collect neighbor chunk nodes
    visited_chunks = set(seed_node_ids)
    
    for start_node in seed_node_ids:
        # Traverse graph up to max_hops
        # Finding neighboring entities, then neighboring chunks of those entities
        current_layer = {start_node}
        for hop in range(max_hops):
            next_layer = set()
            for node in current_layer:
                for neighbor in G.neighbors(node):
                    # If neighbor is an entity, we look at its neighbors (other chunks sharing this entity)
                    if G.nodes[neighbor].get("type") == "entity":
                        for entity_neighbor in G.neighbors(neighbor):
                            if G.nodes[entity_neighbor].get("type") == "chunk":
                                next_layer.add(entity_neighbor)
                    # If neighbor is another chunk (sequential), add it directly
                    elif G.nodes[neighbor].get("type") == "chunk":
                        next_layer.add(neighbor)
            
            # Union new layer chunks into our visited set
            visited_chunks.update(next_layer)
            current_layer = next_layer
            
    # Reconstruct Document objects from node IDs
    result_docs = []
    for nid in visited_chunks:
        node_data = G.nodes[nid]
        result_docs.append(Document(
            page_content=node_data["content"],
            metadata={"source": node_data["source"], "page": node_data["page"]}
        ))
        
    # Keep seed chunks first, then append new ones
    final_docs = []
    seen_content = set()
    
    # Add seeds first
    for seed in seed_chunks:
        if seed.page_content not in seen_content:
            final_docs.append(seed)
            seen_content.add(seed.page_content)
            
    # Add newly traversed documents
    for doc in result_docs:
        if doc.page_content not in seen_content:
            final_docs.append(doc)
            seen_content.add(doc.page_content)
            
    return final_docs


def traverse_graph_and_assign_scores(
    seed_chunks_with_scores: List[tuple],
    G: nx.Graph,
    max_hops: int = 1
) -> List[tuple]:
    """
    Traverses the knowledge graph starting from seed chunks, gets neighbors,
    and assigns them hybrid scores (inherited or default relation score).
    """
    if G is None or G.number_of_nodes() == 0 or not seed_chunks_with_scores:
        return seed_chunks_with_scores
        
    # Extract just the documents for standard traversal
    seeds = [doc for doc, _ in seed_chunks_with_scores]
    seed_scores = {doc.page_content: score for doc, score in seed_chunks_with_scores}
    
    # Traverse graph
    traversed_docs = traverse_graph_context(seeds, G, max_hops=max_hops)
    
    # Map back to tuples with scores
    result = []
    for doc in traversed_docs:
        if doc.page_content in seed_scores:
            # Keep original score for seeds
            result.append((doc, seed_scores[doc.page_content]))
        else:
            # Assign a relation score (e.g., 0.8 * average score of seeds, capped at 0.5)
            avg_seed = sum(seed_scores.values()) / len(seed_scores) if seed_scores else 0.5
            result.append((doc, round(avg_seed * 0.8, 4)))
            
    return result

