from core.config import RetrievalSettings
from retrieval.engine import (
    RetrievalEngine,
    RetrievalRequest,
    ResultChunk,
    _filter_candidates,
    _has_named_doc,
    _limit_chunks_per_doc,
)
from retrieval.query_analyzer import QueryAnalysis


def test_low_complexity_strategy():
    req = RetrievalRequest(query="test", complexity_level="low")
    strategy = RetrievalEngine._resolve_complexity(req)
    assert strategy["search_mode"] == "vector"
    assert strategy["use_graph"] is False
    assert strategy["use_rerank"] is False
    assert strategy["expand_query"] is False


def test_high_complexity_strategy():
    req = RetrievalRequest(query="test", complexity_level="high")
    strategy = RetrievalEngine._resolve_complexity(req)
    assert strategy["search_mode"] == "hybrid"
    assert strategy["use_graph"] is False
    assert strategy["use_rerank"] is True
    assert strategy["expand_query"] is False


def test_complex_strategy_honors_flags():
    req = RetrievalRequest(
        query="test",
        complexity_level="complex",
        use_graph=False,
        use_rerank=False,
        expand_query=False,
        search_mode="hybrid",
    )
    strategy = RetrievalEngine._resolve_complexity(req)
    assert strategy["search_mode"] == "hybrid"
    assert strategy["use_graph"] is False
    assert strategy["use_rerank"] is False
    assert strategy["expand_query"] is False


def test_available_domains_uses_configured_maps():
    settings = RetrievalSettings(
        domain_collections_json='{"quality":"QualityChunk"}',
        domain_graph_dbs_json='{"quality":"quality"}',
    )
    engine = RetrievalEngine(settings)
    domains = engine.available_domains()
    assert domains["default"]["collection_name"] == settings.weaviate_collection
    assert domains["quality"]["collection_name"] == "QualityChunk"
    assert domains["quality"]["graph_database"] == "quality"


def test_metrics_snapshot_defaults():
    engine = RetrievalEngine(RetrievalSettings())
    metrics = engine.get_metrics_snapshot()
    assert metrics["request_count"] == 0
    assert metrics["cache_hit_rate"] == 0.0
    assert "stage_timings_ms" in metrics
    assert "cache_backends" in metrics
    assert "default" in metrics["configured_domains"]


def test_limit_chunks_per_doc_enforces_diversity():
    chunks = [
        ResultChunk(id="1", text="a", doc_name="doc-a", section_name="S1", page=1, score=0.9, source="fused"),
        ResultChunk(id="2", text="b", doc_name="doc-a", section_name="S2", page=2, score=0.8, source="fused"),
        ResultChunk(id="3", text="c", doc_name="doc-a", section_name="S3", page=3, score=0.7, source="fused"),
        ResultChunk(id="4", text="d", doc_name="doc-b", section_name="S1", page=1, score=0.6, source="fused"),
    ]

    limited = _limit_chunks_per_doc(chunks, per_doc_limit=2, total_limit=4)
    assert [chunk.id for chunk in limited] == ["1", "2", "4"]


def test_has_named_doc_rejects_unknown_and_blank():
    assert _has_named_doc(ResultChunk(id="1", text="a", doc_name="doc-a", section_name="S1", page=1, score=0.9, source="fused")) is True
    assert _has_named_doc(ResultChunk(id="2", text="a", doc_name="", section_name="S1", page=1, score=0.9, source="fused")) is False
    assert _has_named_doc(ResultChunk(id="3", text="a", doc_name="unknown", section_name="S1", page=1, score=0.9, source="fused")) is False


def test_filter_candidates_drops_form_like_noise():
    analysis = QueryAnalysis(
        intent="procedural",
        entities=["reactor"],
        expanded_queries=[],
        keywords=["clean", "reactor"],
        precise_lookup=False,
        sub_queries=[],
        domain_terms=["reactor", "cleaning"],
        reasoning_mode="single_hop",
    )
    chunks = [
        ResultChunk(id="1", text="Clean the reactor with purified water and verify the drain valve is closed.", doc_name="doc-a", section_name="Cleaning", page=1, score=0.8, source="vector"),
        ResultChunk(id="2", text="Yes No Date / Time Carried out by SI. No. Tag No Description.", doc_name="doc-a", section_name="Checklist", page=2, score=0.9, source="vector"),
    ]
    kept, summary = _filter_candidates(
        chunks,
        query="How to clean the reactor?",
        analysis=analysis,
        quality_min=0.16,
        grounding_min=0.2,
        candidate_limit=5,
        use_late_interaction=True,
    )
    assert [chunk.id for chunk in kept] == ["1"]
    assert summary["noisy_candidates"] >= 1
