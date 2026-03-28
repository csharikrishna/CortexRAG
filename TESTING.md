# RAG Hybrid Retrieval System — Testing Guide

This guide ensures stability across latency complexities, RAG integrations, and testing harnesses.

## 1. Quick Setup & Health
```bash
# Verify services
curl http://localhost:8000/health
curl http://localhost:8081/v1/.well-known/ready
```

## 2. API Endpoint Testing

### Verify Upload & In-Process Real-time Ingestion
```bash
curl -X POST http://localhost:8000/upload -F "files=@/path/to/SOP.pdf"
```
Expectation: System blocks until ingestion completes entirely, ensuring immediate querying capability right after the 200 OK response.

### Retrieve — Complex Mode
```bash
curl -X POST http://localhost:8000/v1/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "query_text": "What is the standard procedure for cleaning jacketed glass reactors?",
    "complexity_level": "complex",
    "num_chunks": 8
  }'
```
Expectation: `latency_ms` < 800. Results include multi-hop enrichment and reasoning.

### RAG Generation
```bash
curl -X POST http://localhost:8000/v1/rag \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the cleaning procedure?",
    "complexity_level": "high"
  }'
```
Expectation: Synthesized answer returned directly with attached citations.

## 3. Python Unit Testing

Core tests reside within `processor/tests/`:
```bash
cd processor
python -m pytest tests/ -v --tb=short
```

Critical tests to execute before shipping:
- `test_engine_complexity.py` (Validates low/high/complex tier logic constraints)
- `test_evaluator.py` (Validates evaluation harness calculates exact Recall, NDCG, MRR bounds)
- `test_query_analyzer.py` (Ensures keyword extraction correctly skips stopwords)

## 4. Evaluation Harness 

A built-In custom evaluator ranks queries:
```bash
cd processor
python -c "
import asyncio
from retrieval.evaluator import load_cases, evaluate_engine
from retrieval.engine import RetrievalEngine
from core.config import RetrievalSettings

async def run_eval():
    engine = RetrievalEngine(RetrievalSettings())
    await engine.startup()
    cases = load_cases() 
    report = await evaluate_engine(engine, cases)
    print(f'Hit Rate: {report.hit_rate}')
    print(f'P95 Latency: {report.p95_latency_ms} ms')
    await engine.shutdown()

asyncio.run(run_eval())
"
```
Targets to beat:
- Recall@K: ≥ 0.95
- MRR: ≥ 0.95 
- NDCG: ≥ 0.80
- P95 Latency (Complex): < 1000 ms
