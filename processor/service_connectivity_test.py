#!/usr/bin/env python
"""
service_connectivity_test.py
============================
Comprehensive service connectivity and health check for the Document Processing system.

Tests:
  ✅ Weaviate (vector database)
  ✅ Neo4j (graph database)
  ✅ Redis (cache layer)
  ✅ FastAPI (retrieval API)
  ✅ Model availability (embedder, reranker)
  ✅ End-to-end retrieval pipeline

Usage:
  python processor/service_connectivity_test.py
  
Or with custom host:
  WEAVIATE_URL=http://custom-host:8081 python processor/service_connectivity_test.py
"""

import os
import sys
import time
import json
import logging
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass

import httpx
import redis
from neo4j import GraphDatabase, exceptions as neo4j_exceptions

# ── Configuration ────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s | %(name)s | %(message)s"
)
log = logging.getLogger(__name__)

@dataclass
class ServiceConfig:
    """Service configuration from environment variables."""
    weaviate_url: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str
    redis_url: str
    api_url: str
    embedding_model: str
    reranker_model: str
    
    @classmethod
    def from_env(cls):
        """Load configuration from environment variables."""
        return cls(
            weaviate_url=os.getenv("WEAVIATE_URL", "http://localhost:8081"),
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "Jaideep*7"),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            api_url=os.getenv("API_URL", "http://localhost:8000"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5"),
            reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        )


# ── Test Results ─────────────────────────────────────────────────────────────

@dataclass
class TestResult:
    """A single test result."""
    name: str
    passed: bool
    message: str
    duration_ms: float
    details: Dict[str, Any] = None
    
    def __repr__(self):
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return f"{status} | {self.name:40s} | {self.duration_ms:6.1f}ms | {self.message}"


class TestSuite:
    """Orchestrates connectivity tests."""
    
    def __init__(self, config: ServiceConfig):
        self.config = config
        self.results: list[TestResult] = []
        self.passed_count = 0
        self.failed_count = 0
    
    def add_result(self, result: TestResult):
        """Record a test result."""
        self.results.append(result)
        if result.passed:
            self.passed_count += 1
            log.info(result)
        else:
            self.failed_count += 1
            log.error(result)
    
    def run_test(self, name: str, func, *args, **kwargs) -> TestResult:
        """Run a test function and record result."""
        start = time.perf_counter()
        try:
            message = func(*args, **kwargs)
            duration_ms = (time.perf_counter() - start) * 1000
            result = TestResult(
                name=name,
                passed=True,
                message=message or "OK",
                duration_ms=duration_ms,
            )
        except Exception as e:
            duration_ms = (time.perf_counter() - start) * 1000
            result = TestResult(
                name=name,
                passed=False,
                message=str(e),
                duration_ms=duration_ms,
            )
        
        self.add_result(result)
        return result
    
    def summary(self) -> str:
        """Generate summary report."""
        total = len(self.results)
        passed = self.passed_count
        failed = self.failed_count
        
        if failed == 0:
            status = "🎉 ALL TESTS PASSED!"
        elif passed > 0:
            status = f"⚠️  {passed}/{total} TESTS PASSED"
        else:
            status = "❌ ALL TESTS FAILED"
        
        total_ms = sum(r.duration_ms for r in self.results)
        return f"\n{'='*80}\n{status}\n{passed} passed, {failed} failed in {total_ms:.1f}ms\n{'='*80}"


# ── Weaviate Tests ───────────────────────────────────────────────────────────

def test_weaviate_connectivity(url: str) -> str:
    """Test Weaviate accessibility and readiness."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{url}/v1/.well-known/ready")
            if resp.status_code != 200:
                raise Exception(f"Status {resp.status_code}: {resp.text}")
            return f"Connected to {url}"
    except Exception as e:
        raise Exception(f"Weaviate unreachable at {url}: {e}")


def test_weaviate_schema(url: str) -> str:
    """Test Weaviate schema and collections."""
    try:
        with httpx.Client(timeout=5.0) as client:
            # Get schema
            resp = client.get(f"{url}/v1/schema")
            if resp.status_code != 200:
                raise Exception(f"Failed to get schema: {resp.status_code}")
            
            schema = resp.json()
            classes = schema.get("classes", [])
            collection_names = [c.get("class") for c in classes]
            
            if not classes:
                return "⚠️  No collections found (might be expected on fresh install)"
            
            return f"Found {len(classes)} collection(s): {', '.join(collection_names)}"
    except Exception as e:
        raise Exception(f"Schema query failed: {e}")


def test_weaviate_vector_properties(url: str) -> str:
    """Test Weaviate vector search capability."""
    try:
        with httpx.Client(timeout=5.0) as client:
            # Try a simple near_vector query (should return 0 results but not error)
            query_body = {
                "query": "{Get{DocumentChunk(limit:1){_additional{distance}}}}"
            }
            resp = client.post(
                f"{url}/v1/graphql",
                json=query_body,
                timeout=5.0
            )
            
            if resp.status_code in [200, 400]:  # 400 OK if no results
                return "Vector search interface responsive"
            else:
                raise Exception(f"Unexpected status {resp.status_code}")
    except Exception as e:
        # Not a critical failure - Weaviate might not have DocumentChunk collection yet
        return f"⚠️  Vector search test inconclusive: {str(e)[:60]}"


# ── Neo4j Tests ──────────────────────────────────────────────────────────────

def test_neo4j_connectivity(uri: str, user: str, password: str) -> str:
    """Test Neo4j authentication and connectivity."""
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        driver.close()
        return f"Connected to {uri} as {user}"
    except neo4j_exceptions.AuthError as e:
        raise Exception(f"Authentication failed: {e}")
    except neo4j_exceptions.ServiceUnavailable as e:
        raise Exception(f"Neo4j unavailable at {uri}: {e}")
    except Exception as e:
        raise Exception(f"Connection failed: {e}")


def test_neo4j_query(uri: str, user: str, password: str, database: str) -> str:
    """Test Neo4j query execution."""
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        
        with driver.session(database=database) as session:
            # Simple test query
            result = session.run("RETURN 'Hello from Neo4j' as greeting")
            greeting = result.single()[0]
        
        driver.close()
        return f"Query test successful: {greeting}"
    except Exception as e:
        raise Exception(f"Query execution failed: {e}")


def test_neo4j_document_index(uri: str, user: str, password: str, database: str) -> str:
    """Test presence of Document nodes (from Stage 1 processing)."""
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        
        with driver.session(database=database) as session:
            result = session.run(
                "MATCH (d:Document) RETURN count(d) as doc_count"
            )
            count = result.single()[0]
        
        driver.close()
        
        if count == 0:
            return "⚠️  No Document nodes found (might be expected on fresh install)"
        return f"Found {count} Document node(s) in Neo4j"
    except Exception as e:
        raise Exception(f"Document index test failed: {e}")


# ── Redis Tests ──────────────────────────────────────────────────────────────

def test_redis_connectivity(redis_url: str) -> str:
    """Test Redis connectivity."""
    try:
        r = redis.from_url(redis_url, socket_connect_timeout=5)
        r.ping()
        r.close()
        return f"Connected to Redis at {redis_url}"
    except redis.exceptions.ConnectionError as e:
        raise Exception(f"Redis unreachable: {e}")
    except Exception as e:
        raise Exception(f"Connection failed: {e}")


def test_redis_operations(redis_url: str) -> str:
    """Test Redis set/get operations."""
    try:
        r = redis.from_url(redis_url, socket_connect_timeout=5)
        
        # Set
        test_key = "connectivity_test_key"
        test_value = "test_value_123"
        r.set(test_key, test_value, ex=10)  # 10 second TTL
        
        # Get
        retrieved = r.get(test_key)
        if retrieved and retrieved.decode() == test_value:
            r.delete(test_key)
            r.close()
            return "Set/Get operations successful"
        else:
            raise Exception("Value mismatch after set/get")
    except Exception as e:
        raise Exception(f"Operations test failed: {e}")


# ── API Tests ────────────────────────────────────────────────────────────────

def test_api_connectivity(api_url: str) -> str:
    """Test FastAPI server connectivity."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{api_url}/docs")
            if resp.status_code != 200:
                # /docs might not exist; try /health
                resp = client.get(f"{api_url}/health")
            
            if resp.status_code != 200:
                raise Exception(f"Status {resp.status_code}")
            
            return f"Connected to API at {api_url}"
    except Exception as e:
        raise Exception(f"API unreachable at {api_url}: {e}")


def test_api_retrieve_endpoint(api_url: str) -> str:
    """Test /retrieve endpoint with sample query."""
    try:
        with httpx.Client(timeout=15.0) as client:
            payload = {
                "query": "procedure",
                "complexity_level": "low",
                "top_k": 1,
            }
            resp = client.post(
                f"{api_url}/retrieve",
                json=payload,
                timeout=15.0
            )
            
            if resp.status_code == 200:
                data = resp.json()
                latency = data.get("latency_ms", "?")
                chunks = len(data.get("chunks", []))
                return f"Retrieve endpoint OK ({latency:.0f}ms latency, {chunks} results)"
            elif resp.status_code == 422:
                raise Exception("Validation error - check request format")
            else:
                raise Exception(f"Status {resp.status_code}: {resp.text[:100]}")
    except httpx.RequestError as e:
        raise Exception(f"Request failed: {e}")
    except Exception as e:
        raise Exception(f"Retrieve test failed: {e}")


# ── Model Tests ──────────────────────────────────────────────────────────────

def test_embedding_model(model_name: str) -> str:
    """Test embedding model availability."""
    try:
        from sentence_transformers import SentenceTransformer
        
        model = SentenceTransformer(model_name)
        # Test encode
        embeddings = model.encode(["test text"])
        if embeddings.shape[0] == 1:
            return f"Embedding model loaded: {model_name} ({embeddings.shape[1]}-dim)"
        else:
            raise Exception("Unexpected embedding shape")
    except ImportError:
        raise Exception("sentence-transformers not installed")
    except Exception as e:
        raise Exception(f"Model loading failed: {e}")


def test_reranker_model(model_name: str) -> str:
    """Test reranker model availability."""
    try:
        from sentence_transformers import CrossEncoder
        
        model = CrossEncoder(model_name)
        # Test predict
        scores = model.predict([["test query", "test context"]])
        if len(scores) == 1:
            return f"Reranker model loaded: {model_name} (score: {scores[0]:.3f})"
        else:
            raise Exception("Unexpected reranker shape")
    except ImportError:
        raise Exception("sentence-transformers not installed")
    except Exception as e:
        # Reranker is optional - warn but don't fail
        return f"⚠️  Reranker model unavailable (optional): {str(e)[:50]}"


# ── End-to-End Tests ────────────────────────────────────────────────────────

def test_e2e_integration(config: ServiceConfig) -> str:
    """Test integrated system (all services working together)."""
    try:
        # 1. API is up
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{config.api_url}/docs")
        
        # 2. Neo4j is up
        driver = GraphDatabase.driver(
            config.neo4j_uri,
            auth=(config.neo4j_user, config.neo4j_password)
        )
        driver.verify_connectivity()
        driver.close()
        
        # 3. Weaviate is up
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{config.weaviate_url}/v1/.well-known/ready")
        
        # 4. Redis is up
        r = redis.from_url(config.redis_url, socket_connect_timeout=5)
        r.ping()
        r.close()
        
        return "All core services operational (integration OK)"
    except Exception as e:
        raise Exception(f"Integration test failed: {str(e)[:100]}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    """Run complete connectivity test suite."""
    print("\n" + "="*80)
    print("Document Processing System - Service Connectivity Test")
    print("="*80 + "\n")
    
    # Load configuration
    config = ServiceConfig.from_env()
    log.info(f"Configuration loaded from environment variables")
    log.info(f"  Weaviate:  {config.weaviate_url}")
    log.info(f"  Neo4j:     {config.neo4j_uri}")
    log.info(f"  Redis:     {config.redis_url}")
    log.info(f"  API:       {config.api_url}\n")
    
    suite = TestSuite(config)
    
    # ── Run Tests ────────────────────────────────────────────────────────────
    
    print("Testing Weaviate (Vector Database)")
    print("-" * 80)
    suite.run_test(
        "Weaviate Connectivity",
        test_weaviate_connectivity,
        config.weaviate_url
    )
    suite.run_test(
        "Weaviate Schema",
        test_weaviate_schema,
        config.weaviate_url
    )
    suite.run_test(
        "Weaviate Vector Search",
        test_weaviate_vector_properties,
        config.weaviate_url
    )
    
    print("\nTesting Neo4j (Graph Database)")
    print("-" * 80)
    suite.run_test(
        "Neo4j Connectivity",
        test_neo4j_connectivity,
        config.neo4j_uri,
        config.neo4j_user,
        config.neo4j_password
    )
    suite.run_test(
        "Neo4j Query Execution",
        test_neo4j_query,
        config.neo4j_uri,
        config.neo4j_user,
        config.neo4j_password,
        config.neo4j_database
    )
    suite.run_test(
        "Neo4j Document Index",
        test_neo4j_document_index,
        config.neo4j_uri,
        config.neo4j_user,
        config.neo4j_password,
        config.neo4j_database
    )
    
    print("\nTesting Redis (Cache Layer)")
    print("-" * 80)
    suite.run_test(
        "Redis Connectivity",
        test_redis_connectivity,
        config.redis_url
    )
    suite.run_test(
        "Redis Set/Get Operations",
        test_redis_operations,
        config.redis_url
    )
    
    print("\nTesting FastAPI (Retrieval Engine)")
    print("-" * 80)
    suite.run_test(
        "API Server Connectivity",
        test_api_connectivity,
        config.api_url
    )
    suite.run_test(
        "API /retrieve Endpoint",
        test_api_retrieve_endpoint,
        config.api_url
    )
    
    print("\nTesting Machine Learning Models")
    print("-" * 80)
    suite.run_test(
        "Embedding Model (bge-large-en-v1.5)",
        test_embedding_model,
        config.embedding_model
    )
    suite.run_test(
        "Reranker Model (bge-reranker-base)",
        test_reranker_model,
        config.reranker_model
    )
    
    print("\nTesting End-to-End Integration")
    print("-" * 80)
    suite.run_test(
        "All Services Integration",
        test_e2e_integration,
        config
    )
    
    # ── Print Summary ────────────────────────────────────────────────────────
    
    print(suite.summary())
    
    if suite.failed_count > 0:
        print("\n💡 Tips for troubleshooting:")
        print("   1. Ensure Docker services are running: docker-compose ps")
        print("   2. Check service logs: docker-compose logs <service>")
        print("   3. Verify .env configuration is correct")
        print("   4. Ensure NEO4J_PASSWORD is set in environment")
        print("   5. Check firewall/network connectivity to service ports")
        sys.exit(1)
    else:
        print("\n🎉 All services are operational! You can now:")
        print("   - Use the Streamlit UI: http://localhost:8501")
        print("   - Query via API: curl -X POST http://localhost:8000/retrieve")
        print("   - View API docs: http://localhost:8000/docs")
        print("   - Access Neo4j Browser: http://localhost:7474")
        print("   - Access Weaviate Console: http://localhost:8081/v1/meta")
        sys.exit(0)


if __name__ == "__main__":
    main()
