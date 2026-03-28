from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


_NOISE_PATTERNS = [
    re.compile(r"\b(?:yes\s*/\s*no|yes no)\b", re.I),
    re.compile(r"\b(?:date\s*/\s*time|carried out by|sign\s*&\s*date)\b", re.I),
    re.compile(r"\b(?:si\.?\s*no\.?|tag no|description)\b", re.I),
    re.compile(r"\b(?:figure|table)\s+\d+\b", re.I),
]

_ACTION_TERMS = {
    "clean", "cleaning", "flush", "drain", "operate", "operation", "sterilize",
    "sterilization", "verify", "check", "calibrate", "maintenance", "qualify",
    "qualification", "inspect", "record", "collect", "open", "close",
}

_DOMAIN_SYNONYMS = {
    "reactor": ["reactor", "glass reactor", "lined reactor", "ss reactor", "stainless steel reactor"],
    "fermenter": ["fermenter", "bioreactor", "scigenics fermenter"],
    "tank": ["tank", "process tank", "vessel"],
    "quality": ["quality", "qc", "quality control", "compliance", "audit", "validation"],
    "qualification": ["qualification", "oq", "operational qualification"],
    "cleaning": ["cleaning", "clean", "wash", "flush", "rinse"],
    "operation": ["operation", "operate", "startup", "shutdown"],
    "maintenance": ["maintenance", "repair", "servicing"],
}


@dataclass
class ChunkQuality:
    quality_score: float
    grounding_score: float
    metadata_score: float
    lexical_score: float
    late_interaction_score: float
    noise_penalty: float
    noisy: bool
    keep: bool
    reasons: list[str] = field(default_factory=list)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", (text or "").lower())


def unique_tokens(text: str) -> set[str]:
    return set(tokenize(text))


def infer_domain_terms(query: str, keywords: list[str]) -> list[str]:
    query_lower = query.lower()
    seen: set[str] = set()
    terms: list[str] = []
    for canonical, variants in _DOMAIN_SYNONYMS.items():
        if canonical in keywords or any(variant in query_lower for variant in variants):
            if canonical not in seen:
                seen.add(canonical)
                terms.append(canonical)
    for keyword in keywords[:4]:
        if keyword in _ACTION_TERMS and keyword not in seen:
            seen.add(keyword)
            terms.append(keyword)
    return terms[:6]


def domain_expansions(query: str, domain_terms: list[str]) -> list[str]:
    expansions: list[str] = []
    query_lower = query.lower()
    for term in domain_terms:
        variants = _DOMAIN_SYNONYMS.get(term, [])
        for variant in variants[:2]:
            if variant not in query_lower:
                expansions.append(f"{query} {variant}")
    if any(term in {"qualification", "quality"} for term in domain_terms):
        expansions.append(f"{query} validation compliance")
    if any(term in {"cleaning", "operation", "maintenance"} for term in domain_terms):
        expansions.append(f"{query} procedure steps responsibilities")
    return _dedup_texts(expansions)[:3]


def decompose_query(query: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", query.strip())
    lowered = normalized.lower()
    parts: list[str] = []

    split_markers = [
        r"\band then\b",
        r"\bafter\b",
        r"\bbefore\b",
        r"\band\b",
        r",",
    ]
    fragments = [normalized]
    for marker in split_markers:
        next_fragments: list[str] = []
        for fragment in fragments:
            bits = [bit.strip(" .") for bit in re.split(marker, fragment, flags=re.I) if bit.strip(" .")]
            next_fragments.extend(bits if len(bits) > 1 else [fragment])
        fragments = next_fragments

    for fragment in fragments:
        if fragment and fragment.lower() != lowered:
            parts.append(_normalize_clause(fragment))
    if len(parts) < 2 and any(word in lowered for word in ("compare", "difference", "versus", "impact")):
        parts.append(f"{normalized} supporting evidence")
    return _dedup_texts(parts)[:3]


def score_chunk(
    *,
    query: str,
    chunk_text: str,
    section_name: str,
    doc_name: str,
    entities: list[str],
    keywords: list[str],
    domain_terms: list[str],
    source: str,
    hop: int,
) -> ChunkQuality:
    query_tokens = unique_tokens(query)
    text_tokens = unique_tokens(chunk_text)
    section_tokens = unique_tokens(section_name)
    doc_tokens = unique_tokens(doc_name)
    entity_tokens = {entity.lower() for entity in entities}

    lexical_score = _overlap_score(query_tokens, text_tokens)
    section_overlap = _overlap_score(query_tokens | set(domain_terms), section_tokens | doc_tokens)
    entity_overlap = _overlap_score(entity_tokens, text_tokens | section_tokens | doc_tokens) if entity_tokens else 0.0
    keyword_overlap = _overlap_score(set(keywords), text_tokens)
    metadata_score = min(1.0, 0.55 * section_overlap + 0.45 * entity_overlap)
    late_interaction_score = _late_interaction(query_tokens | set(keywords), tokenize(chunk_text))
    grounding_score = min(
        1.0,
        0.4 * lexical_score + 0.2 * keyword_overlap + 0.2 * metadata_score + 0.2 * late_interaction_score,
    )

    reasons: list[str] = []
    noise_penalty = 0.0
    noisy = False
    text_lower = chunk_text.lower()
    for pattern in _NOISE_PATTERNS:
        if pattern.search(text_lower):
            noise_penalty += 0.18
            reasons.append("form_or_table_pattern")
    if len(text_tokens) < 12 and source != "graph":
        noise_penalty += 0.12
        reasons.append("thin_content")
    if not any(term in text_lower for term in domain_terms) and metadata_score < 0.2:
        noise_penalty += 0.08
        reasons.append("weak_domain_match")
    if hop > 0 and grounding_score < 0.18:
        noise_penalty += 0.1
        reasons.append("weak_hop_grounding")

    noisy = noise_penalty >= 0.28 and grounding_score < 0.38
    quality_score = max(
        0.0,
        min(
            1.0,
            0.32 * lexical_score
            + 0.22 * metadata_score
            + 0.18 * keyword_overlap
            + 0.18 * late_interaction_score
            + 0.1 * (1.0 if source == "graph" and metadata_score > 0.2 else 0.0)
            - noise_penalty,
        ),
    )
    keep = quality_score >= 0.16 and not noisy
    if keep and grounding_score >= 0.45:
        reasons.append("strong_grounding")
    elif keep:
        reasons.append("kept_after_filter")
    else:
        reasons.append("dropped_low_quality")

    return ChunkQuality(
        quality_score=round(quality_score, 4),
        grounding_score=round(grounding_score, 4),
        metadata_score=round(metadata_score, 4),
        lexical_score=round(lexical_score, 4),
        late_interaction_score=round(late_interaction_score, 4),
        noise_penalty=round(noise_penalty, 4),
        noisy=noisy,
        keep=keep,
        reasons=_dedup_texts(reasons),
    )


def summarize_grounding(query: str, chunks: list[object]) -> dict[str, float | int | bool]:
    if not chunks:
        return {
            "grounded": False,
            "avg_grounding_score": 0.0,
            "grounded_chunks": 0,
            "weak_chunks": 0,
        }
    scores = [float(getattr(chunk, "grounding_score", 0.0) or 0.0) for chunk in chunks]
    grounded_chunks = sum(1 for score in scores if score >= 0.45)
    avg_grounding = sum(scores) / len(scores)
    return {
        "grounded": grounded_chunks > 0 and avg_grounding >= 0.4,
        "avg_grounding_score": round(avg_grounding, 4),
        "grounded_chunks": grounded_chunks,
        "weak_chunks": len(scores) - grounded_chunks,
        "query_terms": len(unique_tokens(query)),
    }


def classify_failure(
    expected_docs: list[str],
    retrieved_docs: list[str],
    grounding_scores: list[float],
    noisy_results: int,
) -> str:
    expected = {doc.lower() for doc in expected_docs}
    if not retrieved_docs:
        return "no_results"
    if not any(doc.lower() in expected for doc in retrieved_docs):
        return "missed_expected_doc"
    if noisy_results >= max(1, math.ceil(len(retrieved_docs) / 2)):
        return "noisy_top_results"
    if grounding_scores and (sum(grounding_scores) / len(grounding_scores)) < 0.4:
        return "weak_grounding"
    if len(set(retrieved_docs)) <= 1 and len(retrieved_docs) >= 3:
        return "low_diversity"
    return "none"


def _overlap_score(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a))


def _late_interaction(query_tokens: set[str], passage_tokens: list[str]) -> float:
    if not query_tokens or not passage_tokens:
        return 0.0
    windows: list[set[str]] = []
    stride = 12
    width = 24
    for start in range(0, len(passage_tokens), stride):
        windows.append(set(passage_tokens[start:start + width]))
    best = 0.0
    for token in query_tokens:
        token_best = 0.0
        for window in windows:
            if token in window:
                token_best = 1.0
                break
            token_best = max(token_best, _soft_match(token, window))
        best += token_best
    return best / max(1, len(query_tokens))


def _soft_match(token: str, window: set[str]) -> float:
    if len(token) < 4:
        return 0.0
    prefix = token[:4]
    return 0.4 if any(item.startswith(prefix) for item in window) else 0.0


def _normalize_clause(text: str) -> str:
    clause = text.strip()
    clause = re.sub(r"^(and|then)\s+", "", clause, flags=re.I)
    clause = clause[:1].upper() + clause[1:] if clause else clause
    return clause


def _dedup_texts(values: list[str]) -> list[str]:
    seen: set[str] = set()
    items: list[str] = []
    for value in values:
        key = value.lower().strip()
        if key and key not in seen:
            seen.add(key)
            items.append(value.strip())
    return items
