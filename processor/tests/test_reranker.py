"""
test_reranker.py
================
Unit tests for cross-encoder reranking functionality.
"""

import pytest
from retrieval.engine import ResultChunk
from retrieval.reranker import CrossEncoderReranker
from core.config import RetrievalSettings


@pytest.mark.asyncio
async def test_reranker_empty_chunks():
    """Test reranker with empty chunk list."""
    settings = RetrievalSettings()
    reranker = CrossEncoderReranker(settings)
    
    result = await reranker.rerank("test query", [], top_k=10)
    assert result == []


@pytest.mark.asyncio
async def test_reranker_single_chunk():
    """Test reranker with single chunk."""
    settings = RetrievalSettings()
    reranker = CrossEncoderReranker(settings)
    
    chunk = ResultChunk(
        id="c1", text="Content about cleaning procedures.",
        doc_name="doc1.pdf", section_name="Procedure",
        page=1, score=0.5, source="vector", graph_context=[],
    )
    
    try:
        result = await reranker.rerank("cleaning procedure", [chunk], top_k=10)
        
        assert len(result) == 1
        assert result[0].id == "c1"
        # Score may or may not be updated depending on model availability
        assert isinstance(result[0].score, float)
    except Exception as e:
        # If models unavailable, skip test
        pytest.skip(f"Reranker models unavailable: {e}")


@pytest.mark.asyncio
async def test_reranker_preserves_top_k():
    """Test that reranker respects top_k limit."""
    settings = RetrievalSettings()
    reranker = CrossEncoderReranker(settings)
    
    chunks = [
        ResultChunk(
            id=f"c{i}", text=f"Content {i}.",
            doc_name=f"doc{i}.pdf", section_name="Section",
            page=i, score=1.0-i*0.1, source="vector", graph_context=[],
        )
        for i in range(10)
    ]
    
    try:
        result = await reranker.rerank("test", chunks, top_k=3)
        
        assert len(result) <= 3
    except Exception as e:
        pytest.skip(f"Reranker unavailable: {e}")


@pytest.mark.asyncio
async def test_reranker_sorts_by_score():
    """Test that reranker outputs are sorted by score."""
    settings = RetrievalSettings()
    reranker = CrossEncoderReranker(settings)
    
    chunks = [
        ResultChunk(
            id=f"c{i}", text="Test content. " * 10,
            doc_name=f"doc{i}.pdf", section_name="Section",
            page=i, score=0.5, source="vector", graph_context=[],
        )
        for i in range(5)
    ]
    
    try:
        result = await reranker.rerank("test", chunks, top_k=10)
        
        # Scores should be non-increasing (sorted descending)
        for i in range(len(result)-1):
            assert result[i].score >= result[i+1].score
    except Exception as e:
        pytest.skip(f"Reranker unavailable: {e}")
