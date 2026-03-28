"""
retrieval/context_assembler.py
================================
Builds a token-budgeted, deduplicated context string from ResultChunks
for RAG (LLM answer generation). Handles:
  - Near-duplicate removal (Jaccard similarity)
  - Sentence-level snippet extraction around query-relevant content
  - Citation numbering  [1], [2], …
  - Graph context injection ("Related: …")
  - Token budget (default 3072, ~1 token ≈ 4 chars)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from retrieval.engine import ResultChunk


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Citation:
    index: int
    doc_name: str
    section_name: str
    page: int | None
    chunk_id: str


@dataclass
class ContextPayload:
    context_text: str
    citations: list[Citation]
    token_count: int
    chunks_used: int
    chunks_dropped: int


class ContextAssembler:

    def __init__(
        self,
        max_tokens: int = 3072,
        snippet_sentences: int = 5,
        dedup_threshold: float = 0.72,
        inject_graph: bool = True,
    ):
        self.max_tokens = max_tokens
        self.snippet_sentences = snippet_sentences
        self.dedup_threshold = dedup_threshold
        self.inject_graph = inject_graph

    def assemble(self, query: str, chunks: list["ResultChunk"]) -> ContextPayload:
        if not chunks:
            return ContextPayload("No relevant content found.", [], 0, 0, 0)

        grounded = [chunk for chunk in chunks if float(getattr(chunk, "grounding_score", 0.0) or 0.0) >= 0.3]
        if grounded:
            chunks = grounded

        # 1. Dedup
        deduped = _dedup(chunks, self.dedup_threshold)
        dropped = len(chunks) - len(deduped)

        # 2. Sort by doc structure for coherent reading
        sorted_chunks = sorted(deduped, key=lambda c: (c.doc_name, c.page or 0, c.section_name))

        # 3. Extract snippets
        texts = [_snippet(c.text, query, self.snippet_sentences) for c in sorted_chunks]

        # 4. Budget-fill (score-first, then restore structural order)
        scored = sorted(zip(sorted_chunks, texts), key=lambda x: x[0].score, reverse=True)
        budget = self.max_tokens
        selected: list[tuple["ResultChunk", str]] = []
        for chunk, text in scored:
            cost = _tokens(text) + 30
            if cost > budget:
                continue
            selected.append((chunk, text))
            budget -= cost

        dropped += len(deduped) - len(selected)
        selected.sort(key=lambda x: (x[0].doc_name, x[0].page or 0))

        # 5. Build
        citations: list[Citation] = []
        parts: list[str] = []
        for i, (chunk, text) in enumerate(selected, start=1):
            page_str    = f", p.{chunk.page}" if chunk.page else ""
            header      = f"[{i}] {chunk.doc_name} — {chunk.section_name}{page_str}"
            parts.append(f"{header}\n{text.strip()}")
            citations.append(Citation(i, chunk.doc_name, chunk.section_name, chunk.page, chunk.id))

        # 6. Graph block
        if self.inject_graph:
            seen: set[str] = set()
            ents: list[str] = []
            for chunk, _ in selected:
                for e in chunk.graph_context:
                    if e not in seen:
                        ents.append(e)
                        seen.add(e)
            if ents:
                block = f"\n\n[Related: {', '.join(ents[:15])}]"
                if _tokens(block) < budget:
                    parts.append(block)

        context_text = "\n\n---\n\n".join(parts)
        return ContextPayload(
            context_text=context_text,
            citations=citations,
            token_count=_tokens(context_text),
            chunks_used=len(selected),
            chunks_dropped=dropped,
        )

    def build_prompt(self, query: str, payload: ContextPayload) -> str:
        return (
            "You are a precise document assistant. "
            "Answer using only the provided context. "
            "Cite each fact with [N]. "
            "If not found, say so.\n\n"
            f"Context:\n{payload.context_text}\n\n"
            f"Question: {query}\n\nAnswer:"
        )


# ── helpers ───────────────────────────────────────────────────────────────

def _dedup(chunks: list["ResultChunk"], threshold: float) -> list["ResultChunk"]:
    kept: list["ResultChunk"] = []
    kept_sets: list[set[str]] = []
    for chunk in chunks:
        toks = set(_tok(chunk.text))
        if not any(_jaccard(toks, s) >= threshold for s in kept_sets):
            kept.append(chunk)
            kept_sets.append(toks)
    return kept


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _tok(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _snippet(text: str, query: str, max_sentences: int) -> str:
    if max_sentences == 0:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) <= max_sentences:
        return text
    qtoks = set(_tok(query))
    scored = [(i, len(qtoks & set(_tok(s)))) for i, s in enumerate(sentences)]
    best = max(scored, key=lambda x: x[1])[0]
    half = max_sentences // 2
    start = max(0, best - half)
    end = min(len(sentences), start + max_sentences)
    start = max(0, end - max_sentences)
    return " ".join(sentences[start:end])
