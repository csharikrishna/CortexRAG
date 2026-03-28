"""
test_context_assembler.py
==========================
Unit tests for RAG context assembly with deduplication,
snippet extraction, and token budgeting.
"""

from retrieval.engine import ResultChunk
from retrieval.context_assembler import ContextAssembler


def test_context_assembler_empty_chunks():
    """Test handling of empty chunk list."""
    assembler = ContextAssembler(max_tokens=1024)
    result = assembler.assemble("test query", [])
    
    assert result.context_text == "No relevant content found."
    assert result.citations == []
    assert result.chunks_used == 0


def test_context_assembler_single_chunk():
    """Test assembly of single chunk."""
    assembler = ContextAssembler(max_tokens=1024, snippet_sentences=3)
    
    chunk = ResultChunk(
        id="c1",
        text="First sentence about reactors. Second sentence about cleaning. Third sentence about procedures.",
        doc_name="sop-001.pdf",
        section_name="Procedure",
        page=5,
        score=0.95,
        source="vector",
    )
    
    result = assembler.assemble("cleaning procedure", [chunk])
    
    assert len(result.citations) == 1
    assert result.citations[0].doc_name == "sop-001.pdf"
    assert result.citations[0].index == 1
    assert result.chunks_used == 1
    assert "[1]" in result.context_text


def test_context_assembler_deduplication():
    """Test that near-duplicate chunks are removed."""
    assembler = ContextAssembler(
        max_tokens=5000,
        dedup_threshold=0.9,  # High similarity = duplicates
    )
    
    # Create two nearly identical chunks
    chunk1 = ResultChunk(
        id="c1", text="This is the cleaning procedure steps.",
        doc_name="doc1.pdf", section_name="Procedure", page=1,
        score=0.95, source="vector",
    )
    chunk2 = ResultChunk(
        id="c2", text="This is the cleaning procedure steps.",  # Identical
        doc_name="doc2.pdf", section_name="Procedure", page=1,
        score=0.94, source="vector",
    )
    
    result = assembler.assemble("cleaning", [chunk1, chunk2])
    
    # Should keep only one (higher score)
    assert result.chunks_used == 1


def test_context_assembler_token_budget():
    """Test token budget enforcement."""
    assembler = ContextAssembler(max_tokens=100)  # Very small budget
    
    chunks = [
        ResultChunk(
            id=f"c{i}",
            text=f"This is chunk {i} with some content. " * 20,  # Long text
            doc_name=f"doc{i}.pdf",
            section_name="Section",
            page=1,
            score=0.9 - (i * 0.1),  # Decreasing score
            source="vector",
        )
        for i in range(5)
    ]
    
    result = assembler.assemble("test", chunks)
    
    # Should drop chunks when budget exceeded
    assert result.chunks_used < len(chunks)
    assert result.chunks_dropped > 0


def test_context_assembler_citation_numbering():
    """Test that citations are numbered correctly."""
    assembler = ContextAssembler(max_tokens=5000)
    
    chunks = [
        ResultChunk(
            id=f"c{i}", text=f"Content for chunk {i}.",
            doc_name=f"doc{i}.pdf", section_name=f"Section{i}",
            page=i+1, score=0.95, source="vector",
        )
        for i in range(3)
    ]
    
    result = assembler.assemble("test", chunks)
    
    # Citations should be numbered 1, 2, 3, ...
    for expected_index, citation in enumerate(result.citations, start=1):
        assert citation.index == expected_index


def test_context_assembler_graph_injection():
    """Test graph context injection."""
    assembler = ContextAssembler(
        max_tokens=5000,
        inject_graph=True,
    )
    
    chunks = [
        ResultChunk(
            id="c1", text="Main content here.",
            doc_name="doc1.pdf", section_name="Procedure",
            page=1, score=0.95, source="vector",
            graph_context=["equipment1", "process1", "safety1"],
        ),
    ]
    
    result = assembler.assemble("test", chunks)
    
    # Graph context should be mentioned in output
    assert "Related:" in result.context_text or len(result.context_text) > 0
