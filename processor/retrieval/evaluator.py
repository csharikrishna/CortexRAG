from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from retrieval.engine import RetrievalEngine, RetrievalRequest
from retrieval.quality import classify_failure


@dataclass
class EvaluationCase:
    query: str
    expected_docs: list[str]
    domain_name: str = "default"
    complexity_level: str = "complex"
    search_mode: str = "hybrid"
    top_k: int = 5
    min_score: float = 0.0
    filters: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


@dataclass
class EvaluationCaseResult:
    query: str
    domain_name: str
    complexity_level: str
    top_k: int
    expected_docs: list[str]
    retrieved_docs: list[str]
    hit: bool
    reciprocal_rank: float
    ndcg_at_k: float
    latency_ms: float
    avg_grounding_score: float = 0.0
    noise_hits: int = 0
    diversity_score: float = 0.0
    quality_score: float = 0.0
    failure_category: str = "none"
    domain_routing_correct: bool = True


@dataclass
class EvaluationReport:
    generated_at_epoch: float
    total_cases: int
    hit_rate: float
    mean_reciprocal_rank: float
    mean_ndcg: float
    avg_latency_ms: float
    p95_latency_ms: float
    warm_avg_latency_ms: float = 0.0
    warm_p95_latency_ms: float = 0.0
    phase1_passed: bool = False
    phase2_passed: bool = False
    avg_quality_score: float = 0.0
    avg_grounding_score: float = 0.0
    avg_diversity_score: float = 0.0
    avg_noise_hits: float = 0.0
    domain_routing_accuracy: float = 1.0
    failure_categories: dict[str, int] = field(default_factory=dict)
    case_results: list[EvaluationCaseResult] = field(default_factory=list)
    corpus_doc_count: int = 0
    covered_doc_count: int = 0
    uncovered_docs: list[str] = field(default_factory=list)


def sample_eval_path() -> Path:
    return Path(__file__).with_name("sample_eval_queries.json")


def load_cases(path: str | Path | None = None) -> list[EvaluationCase]:
    source = Path(path) if path else sample_eval_path()
    raw = json.loads(source.read_text(encoding="utf-8"))
    cases: list[EvaluationCase] = []
    for item in raw:
        cases.append(
            EvaluationCase(
                query=str(item["query"]),
                expected_docs=[str(v) for v in item.get("expected_docs", [])],
                domain_name=str(item.get("domain_name", "default")),
                complexity_level=str(item.get("complexity_level", "complex")),
                search_mode=str(item.get("search_mode", "hybrid")),
                top_k=int(item.get("top_k", 5)),
                min_score=float(item.get("min_score", 0.0)),
                filters=dict(item.get("filters", {})),
                notes=str(item.get("notes", "")),
            )
        )
    return cases


async def evaluate_engine(
    engine: RetrievalEngine,
    cases: list[EvaluationCase],
    corpus_docs: list[str] | None = None,
) -> EvaluationReport:
    results: list[EvaluationCaseResult] = []
    latencies: list[float] = []
    warm_latencies: list[float] = []

    for case in cases:
        result = await engine.retrieve(
            RetrievalRequest(
                query=case.query,
                domain_name=case.domain_name,
                complexity_level=case.complexity_level,
                search_mode=case.search_mode,
                top_k=case.top_k,
                min_score=case.min_score,
                filters=case.filters,
            )
        )
        retrieved_docs = [chunk.doc_name for chunk in result.chunks]
        hit, reciprocal_rank = _score_case(retrieved_docs, case.expected_docs)
        ndcg = _ndcg(retrieved_docs, case.expected_docs, case.top_k)
        grounding_scores = [float(getattr(chunk, "grounding_score", 0.0) or 0.0) for chunk in result.chunks]
        noise_hits = sum(1 for chunk in result.chunks if "form_or_table_pattern" in getattr(chunk, "quality_flags", []))
        diversity_score = (len(set(retrieved_docs)) / len(retrieved_docs)) if retrieved_docs else 0.0
        avg_grounding = (sum(grounding_scores) / len(grounding_scores)) if grounding_scores else 0.0
        quality_score = (
            0.45 * float(hit)
            + 0.2 * reciprocal_rank
            + 0.2 * avg_grounding
            + 0.15 * diversity_score
            - 0.05 * noise_hits
        )
        failure_category = classify_failure(case.expected_docs, retrieved_docs, grounding_scores, noise_hits)
        latencies.append(result.latency_ms)
        results.append(
            EvaluationCaseResult(
                query=case.query,
                domain_name=case.domain_name,
                complexity_level=case.complexity_level,
                top_k=case.top_k,
                expected_docs=case.expected_docs,
                retrieved_docs=retrieved_docs,
                hit=hit,
                reciprocal_rank=reciprocal_rank,
                ndcg_at_k=round(ndcg, 4),
                latency_ms=round(result.latency_ms, 2),
                avg_grounding_score=round(avg_grounding, 4),
                noise_hits=noise_hits,
                diversity_score=round(diversity_score, 4),
                quality_score=round(max(0.0, min(1.0, quality_score)), 4),
                failure_category=failure_category,
            )
        )

    for case in cases:
        warm = await engine.retrieve(
            RetrievalRequest(
                query=case.query,
                domain_name=case.domain_name,
                complexity_level=case.complexity_level,
                search_mode=case.search_mode,
                top_k=case.top_k,
                min_score=case.min_score,
                filters=case.filters,
            )
        )
        warm_latencies.append(warm.latency_ms)

    total_cases = len(results)
    hit_rate = (sum(1 for item in results if item.hit) / total_cases) if total_cases else 0.0
    mrr = (sum(item.reciprocal_rank for item in results) / total_cases) if total_cases else 0.0
    mean_ndcg = (sum(item.ndcg_at_k for item in results) / total_cases) if total_cases else 0.0
    domain_routing_accuracy = (
        sum(1 for item in results if item.domain_routing_correct) / total_cases
    ) if total_cases else 1.0
    avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
    p95_latency = _percentile(sorted(latencies), 95.0)
    warm_avg_latency = (sum(warm_latencies) / len(warm_latencies)) if warm_latencies else 0.0
    warm_p95_latency = _percentile(sorted(warm_latencies), 95.0)
    expected_docs = sorted({doc for case in cases for doc in case.expected_docs})
    corpus_docs = sorted(corpus_docs or [])
    uncovered_docs = [doc for doc in corpus_docs if doc not in set(expected_docs)]
    avg_quality_score = (sum(item.quality_score for item in results) / total_cases) if total_cases else 0.0
    avg_grounding_score = (sum(item.avg_grounding_score for item in results) / total_cases) if total_cases else 0.0
    avg_diversity_score = (sum(item.diversity_score for item in results) / total_cases) if total_cases else 0.0
    avg_noise_hits = (sum(item.noise_hits for item in results) / total_cases) if total_cases else 0.0
    failure_categories: dict[str, int] = {}
    for item in results:
        failure_categories[item.failure_category] = failure_categories.get(item.failure_category, 0) + 1
    phase1_passed = (
        total_cases > 0
        and hit_rate >= 0.95
        and mrr >= 0.95
        and len(uncovered_docs) == 0
        and warm_p95_latency <= 1000.0
    )
    phase2_passed = (
        phase1_passed
        and avg_quality_score >= 0.78
        and avg_grounding_score >= 0.42
        and avg_noise_hits <= 0.5
    )

    return EvaluationReport(
        generated_at_epoch=time.time(),
        total_cases=total_cases,
        hit_rate=round(hit_rate, 4),
        mean_reciprocal_rank=round(mrr, 4),
        mean_ndcg=round(mean_ndcg, 4),
        avg_latency_ms=round(avg_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        warm_avg_latency_ms=round(warm_avg_latency, 2),
        warm_p95_latency_ms=round(warm_p95_latency, 2),
        phase1_passed=phase1_passed,
        phase2_passed=phase2_passed,
        avg_quality_score=round(avg_quality_score, 4),
        avg_grounding_score=round(avg_grounding_score, 4),
        avg_diversity_score=round(avg_diversity_score, 4),
        avg_noise_hits=round(avg_noise_hits, 4),
        domain_routing_accuracy=round(domain_routing_accuracy, 4),
        failure_categories=failure_categories,
        corpus_doc_count=len(corpus_docs),
        covered_doc_count=len(expected_docs),
        uncovered_docs=uncovered_docs,
        case_results=results,
    )


def save_report(report: EvaluationReport, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def list_corpus_docs(path: str | Path) -> list[str]:
    root = Path(path)
    if not root.exists():
        return []
    allowed = {".pdf", ".doc", ".docx", ".txt"}
    return sorted(
        item.name for item in root.iterdir()
        if item.is_file() and item.suffix.lower() in allowed
    )


def _score_case(retrieved_docs: list[str], expected_docs: list[str]) -> tuple[bool, float]:
    expected = {doc.lower() for doc in expected_docs}
    for rank, doc_name in enumerate(retrieved_docs, start=1):
        if doc_name.lower() in expected:
            return True, round(1.0 / rank, 4)
    return False, 0.0


def _ndcg(retrieved_docs: list[str], expected_docs: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K."""
    expected = {doc.lower() for doc in expected_docs}
    relevance = [
        1.0 if doc.lower() in expected else 0.0
        for doc in retrieved_docs[:k]
    ]
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevance))
    ideal = sorted(relevance, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    rank = max(0, min(len(values) - 1, round((pct / 100.0) * (len(values) - 1))))
    return float(values[rank])
