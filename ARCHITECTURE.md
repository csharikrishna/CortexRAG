# Architecture and System Workflows

This document details the internal design of the **CogniSearch** retrieval engine. It spans knowledge graph generation, vector search, reciprocal rank fusion, and context synthesis.

## 1. High-Level System Architecture

```mermaid
graph TB
    subgraph "User Interfaces"
        UI["Standalone HTML UI<br/>/ui"]
        MCP["MCP Tool<br/>stdio"]
    end

    subgraph "API Layer"
        API["FastAPI Server<br/>(:8000)"]
    end

    subgraph "Retrieval Engine"
        QA["Query Analyzer"]
        EMB["Embedding Service"]
        WR["Weaviate Retriever"]
        NR["Neo4j Retriever"]
        RRF["RRF Fusion"]
        RR["Cross-Encoder Reranker"]
        CA["Context Assembler"]
    end

    subgraph "Data Stores"
        WV["Weaviate<br/>(:8081)"]
        N4J["Neo4j<br/>(:7687)"]
        RD["Redis<br/>(:6379)"]
    end

    UI --> API
    MCP --> API
    API --> QA --> EMB
    EMB --> WR & NR
    WR & NR --> RRF
    RRF --> RR --> CA
    WR --> WV
    NR --> N4J
    API --> RD
```

## 2. Ingestion Pipeline Strategy

When a file hits the `/upload` endpoint, the ingestion lifecycle triggers in real-time execution locally:

1. **Document Loading**: PyMuPDF or `python-docx` fetches unstructured text with metadata.
2. **Slicing & Chunking**: Extracts distinct section blocks preserving logical headers. Maximum size per chunk is 150 words with overlapping sentences to retain continuity.
3. **Context Rewriting**: Enriches text iteratively (e.g. acronym expansion, antecedent resolution).
4. **Vector Embedding**: Converts enriched text to 1024-dimensional arrays using `BAAI/bge-large-en-v1.5`.
5. **Storage Sync**: Chunks save into Weaviate using HNSW ANN and BM25 indices. Context relationships register natively in Neo4j.

## 3. Retrieval Engine Pipeline

Retrieving chunks is dynamically routed down based on execution `complexity_tier`:

| Tier | Search Strategy | Components Included |
|---|---|---|
| **Low** | Vector-only (ANN Search) | None (fastest query bounds) |
| **High** | Hybrid Search | Dense Vector + Sparse BM25 + Cross-Encoder Rerank |
| **Complex** | Hybrid + Multi-hop Graph | BM25 + Graph Expansion + Query Reformulation + Depth Reranking |

### Reciprocal Rank Fusion (RRF)
Upon receiving diverse chunk results from disparate DB protocols (Weaviate similarity lists vs. Neo4j relationship links), the list combines seamlessly adopting the formula: `Score = sum(1 / (K + Rank(i)))`. 

### Context Assembly
Top documents are bundled. Subsets undergo dedup mapping and text truncation per sentence context, injecting reference metadata directly into standard `SYSTEM PROMPTS` for the downstream RAG response.
