"""
retrieval/query_analyzer.py
============================
Intent classification, keyword extraction, and rule-based query expansion.
No external model needed — pure Python, runs in microseconds.
NER is attempted via transformers (dslim/bert-base-NER) but gracefully
degrades to keyword extraction if the package isn't available.
"""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from core.logger import log
from retrieval.quality import decompose_query, domain_expansions, infer_domain_terms


@dataclass
class QueryAnalysis:
    intent: str
    entities: list[str]
    expanded_queries: list[str]
    keywords: list[str]
    precise_lookup: bool
    sub_queries: list[str]
    domain_terms: list[str]
    reasoning_mode: str


_STOP_WORDS = {
    "the","a","an","is","are","was","were","be","been","have","has","had",
    "do","does","did","will","would","could","should","may","might","can",
    "in","on","at","to","for","of","with","by","from","about","into",
    "and","or","but","not","no","what","which","who","how","when","where",
    "why","that","this","these","those","it","its","me","my","we","our",
    "you","your","he","his","she","her","they","their","than","so","if","as",
}

_INTENT_PATTERNS = [
    ("procedural",  re.compile(r"\b(how to|steps|procedure|guide|protocol)\b", re.I)),
    ("comparative", re.compile(r"\b(compare|difference|vs|versus|better|worse)\b",      re.I)),
    ("analytical",  re.compile(r"\b(why|cause|reason|explain|analysis|impact)\b",       re.I)),
    ("factual",     re.compile(r"\b(what is|what are|define|definition|list)\b",        re.I)),
]


class QueryAnalyzer:

    def __init__(self, enable_ner: bool = False):
        self._ner = None
        self._ner_tried = False
        self._enable_ner = enable_ner
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="query_analyzer")

    async def analyze(self, query: str, expand: bool = True) -> QueryAnalysis:
        loop = asyncio.get_running_loop()
        entities, keywords = await loop.run_in_executor(
            self._executor, lambda: self._extract(query)
        )
        domain_terms = infer_domain_terms(query, keywords)
        sub_queries = decompose_query(query)
        expanded = _expand(query, keywords, domain_terms, sub_queries) if expand else []
        precise_lookup = _is_precise_lookup(query, keywords, entities)
        return QueryAnalysis(
            intent=_intent(query),
            entities=entities,
            expanded_queries=expanded[:2],
            keywords=keywords,
            precise_lookup=precise_lookup,
            sub_queries=sub_queries[:3],
            domain_terms=domain_terms,
            reasoning_mode=_reasoning_mode(query, precise_lookup, sub_queries),
        )

    def _extract(self, query: str) -> tuple[list[str], list[str]]:
        keywords = _keywords(query)
        entities = _heuristic_entities(query, keywords)
        if entities or not self._enable_ner:
            return entities, keywords

        if not self._ner_tried:
            self._ner_tried = True
            try:
                from transformers import pipeline
                self._ner = pipeline(
                    "ner",
                    model="dslim/bert-base-NER",
                    aggregation_strategy="simple",
                    device=-1,
                )
                log.info("NER model loaded for query analysis.")
            except Exception:
                log.debug("NER model unavailable — using keyword fallback.")

        if self._ner:
            try:
                entities = list({
                    r["word"].strip()
                    for r in self._ner(query)
                    if r.get("score", 0) > 0.85 and len(r["word"].strip()) > 1
                })
            except Exception as exc:
                log.warning("NER inference failed: %s", exc)

        if not entities:
            entities = _heuristic_entities(query, keywords)

        return entities, keywords


def _intent(query: str) -> str:
    for intent, pat in _INTENT_PATTERNS:
        if pat.search(query):
            return intent
    return "factual"


def _keywords(query: str) -> list[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9']+", query.lower())
            if t not in _STOP_WORDS and len(t) > 2]


def _heuristic_entities(query: str, keywords: list[str]) -> list[str]:
    seen: set[str] = set()
    entities: list[str] = []

    patterns = [
        r"\b[A-Z]{1,4}(?:-[A-Z0-9]{1,6})+\b",
        r"\b\d+(?:KL|L|kg|bar|C)\b",
        r"\b(?:reactor|fermenter|tank|cold room|quality control|qualification)\b",
    ]
    for pattern in patterns:
        for match in re.findall(pattern, query, flags=re.I):
            token = match.strip()
            key = token.lower()
            if len(token) > 1 and key not in seen:
                seen.add(key)
                entities.append(token)

    for token in query.split():
        cleaned = token.strip(".,;:!?()")
        if cleaned and cleaned[:1].isupper() and len(cleaned) > 2:
            key = cleaned.lower()
            if key not in seen:
                seen.add(key)
                entities.append(cleaned)

    for token in keywords[:4]:
        if token not in seen:
            seen.add(token)
            entities.append(token)

    return entities[:8]


def _expand(query: str, keywords: list[str], domain_terms: list[str], sub_queries: list[str]) -> list[str]:
    expansions: list[str] = []
    q = query.strip()

    # Strip question preamble → declarative form
    declarative = re.sub(
        r"^(what is|what are|how does|how do|define|explain)\s+", "", q, flags=re.I
    )
    if declarative != q:
        expansions.append(declarative.capitalize())

    # Add "procedure" context for operational queries
    if any(k in q.lower() for k in ("operation", "cleaning", "maintenance", "qualify")):
        expansions.append(f"{q} SOP steps")

    # Keyword-only bag for BM25 branch
    if len(keywords) >= 3:
        expansions.append(" ".join(keywords[:5]))

    expansions.extend(domain_expansions(q, domain_terms))
    expansions.extend(sub_queries[:2])
    return expansions[:4]


def _is_precise_lookup(query: str, keywords: list[str], entities: list[str]) -> bool:
    query_lower = query.lower()
    exact_lookup_patterns = [
        r"\bwhich document\b",
        r"\bwhere can i find\b",
        r"\boperation and cleaning procedure for\b",
        r"\boperational qualification document\b",
        r"\bfunctional procedure of quality control\b",
    ]
    if any(re.search(pattern, query_lower) for pattern in exact_lookup_patterns):
        return True

    has_equipment_code = bool(re.search(r"\b[A-Z]{1,4}(?:-[A-Z0-9]{1,6})+\b", query))
    has_capacity_token = bool(re.search(r"\b\d+(?:KL|L)\b", query, flags=re.I))
    domain_hits = {
        "reactor", "fermenter", "tank", "cold room", "quality control", "qualification"
    }
    has_domain_focus = any(term in query_lower for term in domain_hits)

    if has_equipment_code or (has_capacity_token and has_domain_focus):
        return True

    return len(entities) >= 2 and len(keywords) <= 8 and has_domain_focus


def _reasoning_mode(query: str, precise_lookup: bool, sub_queries: list[str]) -> str:
    query_lower = query.lower()
    if precise_lookup:
        return "document_lookup"
    if sub_queries or any(term in query_lower for term in ("after", "before", "while", "during", "impact", "compare")):
        return "multi_hop"
    if any(term in query_lower for term in ("why", "cause", "reason", "analysis")):
        return "analytical"
    return "single_hop"
