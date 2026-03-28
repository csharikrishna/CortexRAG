# CogniSearch: Enterprise RAG Intelligence Engine

This project is a **production-grade, multi-tier Retrieval-Augmented Generation (RAG) platform** designed for enterprise document intelligence. It ingests PDF and DOCX files securely, extracting structured data, tables, and relationships to answer complex queries with sub-second latency via a multi-strategy retrieval API.

## Core Features
- **Real-time Document Upload & Indexing**: Ingest files instantly via REST API.
- **Hybrid Retrieval Engine**: Fuses dense semantic search (BAAI/bge-large-en-v1.5) and sparse lexical search (BM25) using Reciprocal Rank Fusion (RRF).
- **Knowledge Graph Integration**: Constructs Neo4j networks on the fly for multi-hop graph intelligence.
- **Complexity-Aware Routing**: Routes queries as `low`, `high`, or `complex` depending on required latency and depth.
- **Cross-Encoder Reranking**: Re-orders candidates with precision models for top-tier relevancy.

## Quick Start

### 1. Prerequisites
- Docker & Docker Compose
- Python 3.10+
- Models: (Handled automatically on first run via `sentence-transformers`)

### 2. Environment Variables
Create a `.env` file in the `processor/` directory:
```env
LLM_PROVIDER=ollama
OLLAMA_URL=http://host.docker.internal:11434
OLLAMA_MODEL=llama3
NEO4J_PASSWORD=your_secure_password
```

### 3. Spin Up the Services
Start the supporting databases and the FastAPI server:
```bash
docker-compose up --build -d
```
Note: Ensure Docker is allocated adequate memory. Weaviate and Neo4j depend heavily on RAM for speed.

### 4. API & UI Interface
Once running, you can interact with the system via:
- **Standalone Web UI**: `http://localhost:8000/ui`
- **Swagger Documentation**: `http://localhost:8000/docs`

## Usage Examples

### 1. Upload Document (Real-time Ingestion)
```bash
curl -X POST "http://localhost:8000/upload" -F "files=@/path/to/SOP.pdf"
```
The file will be chunked, embedded, and mapped into both Weaviate and Neo4j immediately.

### 2. Querying (RAG Generation)
```bash
curl -X POST "http://localhost:8000/v1/rag" \
     -H "Content-Type: application/json" \
     -d '{
       "query": "What is the cleaning procedure?",
       "complexity_level": "complex"
     }'
```

## Related Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) - Deep dive into system internals, pipeline workflows, and Mermaid architecture diagrams.
- [TESTING.md](TESTING.md) - Local development, testing framework evaluation, and deployment checklist.
