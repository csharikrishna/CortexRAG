from importlib import import_module

import api_server
from retrieval.engine import RetrievalResult, ResultChunk


pytest = import_module("pytest")
TestClient = pytest.importorskip("fastapi.testclient").TestClient
client = TestClient(api_server.app)


def _dummy_result(query: str) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        expanded_queries=[],
        sub_queries=[],
        chunks=[
            ResultChunk(
                id="c1",
                text="Cleaning procedure details",
                doc_name="sop-1.pdf",
                section_name="Procedure",
                page=1,
                score=0.99,
                source="vector",
                grounding_score=0.82,
                quality_score=0.88,
                quality_flags=["strong_grounding"],
                retrieval_signals={"grounding_score": 0.82, "quality_score": 0.88},
            )
        ],
        total_candidates=1,
        latency_ms=12.0,
        grounding_summary={"grounded": True, "avg_grounding_score": 0.82},
        quality_summary={"kept_candidates": 1, "dropped_candidates": 0},
    )


def test_retrieve_validates_text_or_query():
    res = client.post("/v1/retrieve", json={"domain_name": "qa", "complexity_level": "low"})
    assert res.status_code == 422
    body = res.json()
    assert body["status"] == "error"
    assert body["error"] == "validation_error"


def test_retrieve_routes_domain_and_complexity(monkeypatch):
    seen = {}

    async def fake_retrieve(req):
        seen["req"] = req
        return _dummy_result(req.query)

    monkeypatch.setattr(api_server._engine, "retrieve", fake_retrieve)

    payload = {
        "text": "How to clean the reactor?",
        "domain_name": "biotech",
        "complexity_level": "low",
        "top_k": 3,
    }

    res = client.post("/v1/retrieve", json=payload)
    assert res.status_code == 200

    body = res.json()
    assert body["query"] == payload["text"]
    assert body["results"]
    assert body["grounding_summary"]["grounded"] is True

    req = seen["req"]
    assert req.domain_name == "biotech"
    assert req.complexity_level == "low"
    assert req.query == payload["text"]


def test_retrieve_routes_search_mode(monkeypatch):
    seen = {}

    async def fake_retrieve(req):
        seen["req"] = req
        return _dummy_result(req.query)

    monkeypatch.setattr(api_server._engine, "retrieve", fake_retrieve)

    payload = {
        "query": "Find reactor operation steps",
        "domain_name": "biotech",
        "complexity_level": "complex",
        "search_mode": "hybrid",
    }

    res = client.post("/v1/retrieve", json=payload)
    assert res.status_code == 200
    assert seen["req"].search_mode == "hybrid"


def test_retrieve_metrics_endpoint(monkeypatch):
    monkeypatch.setattr(
        api_server._engine,
        "get_metrics_snapshot",
        lambda: {
            "ready": True,
            "request_count": 12,
            "cache_hits": 4,
            "cache_misses": 8,
            "error_count": 1,
            "last_latency_ms": 42.5,
            "avg_latency_ms": 38.0,
            "p50_latency_ms": 35.0,
            "p95_latency_ms": 80.0,
            "cache_hit_rate": 0.3333,
            "configured_domains": {
                "default": {
                    "collection_name": "DocumentChunk",
                    "graph_database": "neo4j",
                }
            },
        },
    )

    res = client.get("/v1/retrieve/metrics")
    assert res.status_code == 200
    body = res.json()
    assert body["request_count"] == 12
    assert body["configured_domains"]["default"]["collection_name"] == "DocumentChunk"


def test_retrieve_domains_endpoint(monkeypatch):
    monkeypatch.setattr(
        api_server._engine,
        "available_domains",
        lambda: {
            "default": {"collection_name": "DocumentChunk", "graph_database": "neo4j"},
            "quality": {"collection_name": "QualityChunk", "graph_database": "quality"},
        },
    )

    res = client.get("/v1/retrieve/domains")
    assert res.status_code == 200
    body = res.json()
    assert "quality" in body["domains"]
    assert body["domains"]["quality"]["graph_database"] == "quality"


def test_retrieve_contract_endpoint():
    res = client.get("/v1/retrieve/contract")
    assert res.status_code == 200
    body = res.json()
    assert body["contract_version"]
    assert "query" in body["retrieve_fields"]
    assert "grounding_summary" in body["rag_fields"]


def test_v1_rag_routes_domain_and_returns_answer(monkeypatch):
    seen = {}

    async def fake_retrieve(req):
        seen["req"] = req
        return _dummy_result(req.query)

    async def fake_call_llm(system, prompt, max_tokens):
        return "Use the cleaning procedure in the cited SOP [1]."

    monkeypatch.setattr(api_server._engine, "retrieve", fake_retrieve)
    monkeypatch.setattr(api_server, "_call_llm", fake_call_llm)

    payload = {
        "query": "How to clean the reactor?",
        "domain_name": "biotech",
        "complexity_level": "complex",
        "search_mode": "hybrid",
        "top_k": 3,
        "max_tokens": 128,
    }

    res = client.post("/v1/rag", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["query"] == payload["query"]
    assert body["answer"]
    assert body["citations"]
    assert seen["req"].domain_name == "biotech"
    assert seen["req"].search_mode == "hybrid"
