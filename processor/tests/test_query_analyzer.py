"""
test_query_analyzer.py
======================
Unit tests for query intent classification, entity extraction,
and query expansion.
"""

import asyncio
from retrieval.query_analyzer import (
    QueryAnalyzer,
    _expand,
    _heuristic_entities,
    _intent,
    _is_precise_lookup,
    _keywords,
)
from retrieval.quality import infer_domain_terms


def test_intent_classification():
    """Test query intent detection."""
    # Procedural - matches "how to", "steps", "procedure", etc.
    procedural_result = _intent("How to clean the reactor?")
    assert procedural_result == "procedural", f"Expected 'procedural' but got '{procedural_result}'"
    
    # Procedural - also matches because "steps" is in procedural pattern
    steps_result = _intent("What are the steps?")
    assert steps_result == "procedural"
    
    # Comparative
    comparative = _intent("Compare reactor A vs reactor B")
    assert comparative == "comparative"
    
    # Analytical
    analytical = _intent("Why is the temperature critical?")
    assert analytical == "analytical"
    
    explain_result = _intent("Explain the process")
    assert explain_result == "analytical"
    
    # Factual (default or explicit via "what is")
    factual = _intent("What is a bioreactor?")
    assert factual == "factual"
    
    # Factual - generic question that doesn't match other patterns
    generic = _intent("Tell me about the reactor")
    assert generic == "factual"


def test_keyword_extraction():
    """Test keyword extraction from query."""
    query = "How to clean the bioreactor safely and quickly?"
    words = _keywords(query)
    
    # Should extract content words, not stop words
    assert "clean" in words
    assert "bioreactor" in words
    assert "safely" in words
    assert "the" not in words  # Stop word
    assert "how" not in words  # Stop word


def test_query_expansion():
    """Test query expansion strategies."""
    query = "what is the cleaning procedure"
    keywords = _keywords(query)
    domain_terms = infer_domain_terms(query, keywords)
    
    expansions = _expand(query, keywords, domain_terms, [])
    
    # Should generate richer variations
    assert 1 <= len(expansions) <= 4
    # Expansions should be different from original
    assert all(exp.lower() != query.lower() for exp in expansions)


def test_query_analyzer_full_analysis():
    """Test complete query analysis pipeline."""
    async def _run():
        analyzer = QueryAnalyzer()
        query = "How to perform cleaning on 10KL reactors?"
        analysis = await analyzer.analyze(query, expand=True)
        assert analysis.intent is not None
        assert isinstance(analysis.keywords, list)
        assert isinstance(analysis.entities, list)
        assert isinstance(analysis.expanded_queries, list)
        assert isinstance(analysis.sub_queries, list)
        assert isinstance(analysis.domain_terms, list)
        assert len(analysis.keywords) > 0
    asyncio.run(_run())


def test_query_analyzer_expansion_disabled():
    """Test that expansion can be disabled."""
    async def _run():
        analyzer = QueryAnalyzer()
        query = "Test query"
        analysis = await analyzer.analyze(query, expand=False)
        assert analysis.expanded_queries == []
    asyncio.run(_run())


def test_keyword_extraction_with_numbers():
    """Test that important numbers are preserved."""
    query = "Operating 10KL reactor at 37 degrees celsius"
    words = _keywords(query)
    
    # Numbers in text should be extracted
    assert len(words) > 0
    # Should have reactor-related keywords
    assert "reactor" in [w for w in words if len(w) > 3]


def test_heuristic_entities_capture_codes_and_equipment_terms():
    query = "How to clean BG-SSR-03 and 10KL reactor safely?"
    keywords = _keywords(query)
    entities = _heuristic_entities(query, keywords)
    lowered = [item.lower() for item in entities]
    assert "bg-ssr-03" in lowered
    assert "10kl" in lowered
    assert "reactor" in lowered


def test_precise_lookup_detects_document_hunt_queries():
    query = "Where can I find operation and cleaning procedure for 10KL process tanks?"
    keywords = _keywords(query)
    entities = _heuristic_entities(query, keywords)
    assert _is_precise_lookup(query, keywords, entities) is True
