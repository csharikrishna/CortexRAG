from __future__ import annotations

import asyncio
import json
from pathlib import Path

from retrieval.engine import RetrievalResult, ResultChunk
from retrieval.evaluator import (
    EvaluationCase,
    _ndcg,
    evaluate_engine,
    list_corpus_docs,
    load_cases,
    save_report,
)


class DummyEngine:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = {}

    async def retrieve(self, request):
        docs = self.mapping.get(request.query, [])
        call_count = self.calls.get(request.query, 0)
        self.calls[request.query] = call_count + 1
        chunks = [
            ResultChunk(
                id=f"c{idx}",
                text=f"Context from {doc}",
                doc_name=doc,
                section_name="Procedure",
                page=idx + 1,
                score=0.9 - (idx * 0.1),
                source="vector",
            )
            for idx, doc in enumerate(docs)
        ]
        return RetrievalResult(
            query=request.query,
            expanded_queries=[],
            sub_queries=[],
            chunks=chunks,
            total_candidates=len(chunks),
            latency_ms=25.0 if call_count == 0 else 4.0,
        )


def test_load_cases(tmp_path: Path):
    source = tmp_path / "cases.json"
    source.write_text(
        json.dumps(
            [
                {
                    "query": "How to clean?",
                    "expected_docs": ["doc-a.pdf"],
                    "top_k": 3,
                }
            ]
        ),
        encoding="utf-8",
    )

    cases = load_cases(source)
    assert len(cases) == 1
    assert cases[0].query == "How to clean?"
    assert cases[0].expected_docs == ["doc-a.pdf"]


def test_list_corpus_docs_filters_supported_extensions(tmp_path: Path):
    (tmp_path / "a.pdf").write_text("", encoding="utf-8")
    (tmp_path / "b.docx").write_text("", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("", encoding="utf-8")
    docs = list_corpus_docs(tmp_path)
    assert docs == ["a.pdf", "b.docx"]


def test_evaluate_engine_and_save_report(tmp_path: Path):
    engine = DummyEngine(
        {
            "How to clean?": ["doc-a.pdf", "doc-b.pdf"],
            "Where is OQ?": ["doc-c.pdf"],
        }
    )
    cases = [
        EvaluationCase(query="How to clean?", expected_docs=["doc-a.pdf"]),
        EvaluationCase(query="Where is OQ?", expected_docs=["doc-x.pdf"]),
    ]

    report = asyncio.run(evaluate_engine(engine, cases, corpus_docs=["doc-a.pdf", "doc-b.pdf", "doc-c.pdf"]))
    assert report.total_cases == 2
    assert report.hit_rate == 0.5
    assert report.mean_reciprocal_rank == 0.5
    assert report.mean_ndcg >= 0.0  # NDCG metric is present and computed
    assert report.domain_routing_accuracy == 1.0  # All default domain
    assert report.warm_avg_latency_ms == 4.0
    assert report.warm_p95_latency_ms == 4.0
    assert report.phase1_passed is False
    assert report.phase2_passed is False
    assert report.covered_doc_count == 2
    assert report.corpus_doc_count == 3
    assert report.uncovered_docs == ["doc-b.pdf", "doc-c.pdf"]
    assert report.failure_categories["missed_expected_doc"] == 1

    target = tmp_path / "report.json"
    saved = save_report(report, target)
    assert saved.exists()
    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["total_cases"] == 2
    assert "mean_ndcg" in payload
    assert "domain_routing_accuracy" in payload


def test_ndcg_calculation():
    """Test NDCG@K with known values."""
    # Perfect ranking: expected doc at rank 1
    assert _ndcg(["a.pdf", "b.pdf"], ["a.pdf"], k=5) == 1.0
    # Expected doc at rank 2
    ndcg_rank2 = _ndcg(["b.pdf", "a.pdf"], ["a.pdf"], k=5)
    assert 0.0 < ndcg_rank2 < 1.0
    # No relevant docs retrieved
    assert _ndcg(["b.pdf", "c.pdf"], ["a.pdf"], k=5) == 0.0
    # Empty retrieval
    assert _ndcg([], ["a.pdf"], k=5) == 0.0

