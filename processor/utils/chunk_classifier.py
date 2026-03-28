from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from indexing.chunking import Chunk


@dataclass
class ClassificationResult:
    category: str
    confidence: float
    keywords: list[str]
    summary: str


_CATEGORY_TERMS = {
    "SOP": {
        "sop", "procedure", "operating", "operation", "cleaning", "startup",
        "shutdown", "instruction", "checklist", "equipment", "reactor",
        "fermenter", "tank", "line clearance",
    },
    "Quality": {
        "quality", "qa", "qc", "audit", "compliance", "validation",
        "qualification", "deviation", "oos", "review", "approval",
        "inspection", "verification",
    },
    "Protocols": {
        "protocol", "method", "experimental", "experiment", "assay",
        "analysis", "workflow", "sample", "incubate", "centrifuge",
        "technical", "lab", "laboratory",
    },
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z][a-zA-Z0-9/-]*\b", text.lower())


def classify_document_chunks(chunks: list[Chunk]) -> dict[str, ClassificationResult]:
    docs: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        docs.setdefault(chunk.doc_name, []).append(chunk)

    results: dict[str, ClassificationResult] = {}
    for doc_name, doc_chunks in docs.items():
        title_text = re.sub(r"\.[A-Za-z0-9]+$", "", doc_name).replace("_", " ")
        body_text = " ".join((c.normalized_text or c.rewritten_text or c.text or "") for c in doc_chunks[:20])
        tokens = _tokenize(f"{title_text} {body_text}")
        counts = Counter(tokens)

        scores: dict[str, int] = {}
        for category, terms in _CATEGORY_TERMS.items():
            title_hits = sum(3 for term in terms if term in title_text.lower())
            body_hits = sum(counts.get(term, 0) for term in terms)
            scores[category] = title_hits + body_hits

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        best_category, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0
        confidence = 0.55
        if best_score > 0:
            confidence = min(0.99, round(0.55 + ((best_score - second_score) / max(best_score, 1)) * 0.35, 2))

        keywords = [
            term for term in _CATEGORY_TERMS[best_category]
            if term in counts or term in title_text.lower()
        ][:6]
        if not keywords:
            keywords = [tok for tok, _ in counts.most_common(6)]

        summary = (
            f"{title_text} is classified as {best_category} because the document is primarily focused on "
            f"{', '.join(keywords[:3])}."
        )
        results[doc_name] = ClassificationResult(
            category=best_category,
            confidence=confidence,
            keywords=keywords[:6],
            summary=summary,
        )

    return results


def apply_document_classification(chunks: list[Chunk]) -> dict[str, ClassificationResult]:
    results = classify_document_chunks(chunks)
    for chunk in chunks:
        result = results.get(chunk.doc_name)
        if result is None:
            continue
        chunk.category = result.category
        chunk.category_confidence = result.confidence
        chunk.category_keywords = list(result.keywords)
        chunk.category_summary = result.summary
    return results
