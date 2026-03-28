"""
retrieval/engine.py
====================
Retrieval orchestrator wired to your existing stack:
  - databases.weaviate_store  (already stores your Chunk embeddings)
  - databases.graphdb         (Neo4jGraph — already has your document graph)
  - indexing.embedding        (your existing SentenceTransformer embedder)
  - indexing.chunking         (your Chunk dataclass)

Pipeline:
  Query → Analysis → Embed → Parallel(Weaviate hybrid + Neo4j graph)
       → RRF fusion → Cross-encoder rerank → Graph enrichment → Result

All I/O is async; heavy inference runs in ThreadPoolExecutors.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from core.config import RetrievalSettings
from core.logger import log
from retrieval.query_analyzer import QueryAnalyzer, QueryAnalysis
from retrieval.quality import score_chunk, summarize_grounding
from retrieval.reranker import CrossEncoderReranker
from retrieval.retrieval_store import WeaviateRetriever, Neo4jRetriever
from retrieval.cache import ResultCache


# ─────────────────────────────────────────────
#  Data Models
# ─────────────────────────────────────────────

@dataclass
class RetrievalRequest:
    query: str
    domain_name: str = "default"
    complexity_level: str = "complex"
    top_k: int = 10
    min_score: float = 0.0
    filters: dict[str, Any] = field(default_factory=dict)   # e.g. {"doc_name": "sop-001"}
    use_graph: bool = True
    use_rerank: bool = True
    expand_query: bool = True
    search_mode: str = "hybrid"                            # "hybrid" | "vector"
    explain: bool = False


@dataclass
class ResultChunk:
    id: str
    text: str
    doc_name: str
    section_name: str
    page: int | None
    score: float
    source: str                              # "vector" | "graph" | "fused"
    graph_context: list[str] = field(default_factory=list)
    highlight_spans: list[tuple[int, int]] = field(default_factory=list)
    grounding_score: float = 0.0
    quality_score: float = 0.0
    quality_flags: list[str] = field(default_factory=list)
    hop: int = 0
    retrieval_signals: dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    expanded_queries: list[str]
    sub_queries: list[str]
    chunks: list[ResultChunk]
    total_candidates: int
    latency_ms: float
    pipeline_trace: dict[str, float] | None = None
    grounding_summary: dict[str, Any] | None = None
    quality_summary: dict[str, Any] | None = None


@dataclass
class RetrievalMetrics:
    request_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    error_count: int = 0
    last_latency_ms: float = 0.0
    recent_latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=200))


# ─────────────────────────────────────────────
#  Reciprocal Rank Fusion
# ─────────────────────────────────────────────

def _rrf(ranked_lists: list[list[ResultChunk]], k: int = 60) -> list[ResultChunk]:
    scores: dict[str, float] = {}
    by_id: dict[str, ResultChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (k + rank)
            if chunk.id not in by_id or chunk.score > by_id[chunk.id].score:
                by_id[chunk.id] = chunk
    fused = []
    for cid, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        c = by_id[cid]
        c.score = rrf_score
        c.source = "fused"
        fused.append(c)
    return fused


# ─────────────────────────────────────────────
#  Engine
# ─────────────────────────────────────────────

class RetrievalEngine:

    def __init__(self, settings: RetrievalSettings):
        self.settings = settings
        self._embed_executor = ThreadPoolExecutor(
            max_workers=max(1, settings.embed_executor_workers),
            thread_name_prefix="embed",
        )
        self._model = None          # loaded lazily on first query
        self.analyzer = QueryAnalyzer(enable_ner=settings.query_ner_enabled)
        self.reranker = CrossEncoderReranker(settings)
        self.vector_retriever = WeaviateRetriever(settings)
        self.graph_retriever = Neo4jRetriever(settings)
        self.cache = ResultCache(settings)
        self._ready = False
        self._metrics = RetrievalMetrics()
        self._metrics.recent_latencies_ms = deque(maxlen=max(50, settings.metrics_window_size))
        self._metrics_lock = Lock()
        self._stage_latencies: dict[str, deque[float]] = {
            stage: deque(maxlen=max(50, settings.metrics_window_size))
            for stage in (
                "query_analysis_ms",
                "embedding_ms",
                "retrieval_ms",
                "fusion_ms",
                "multi_hop_ms",
                "rerank_ms",
                "graph_enrich_ms",
                "cache_hit_ms",
                "total_ms",
            )
        }
        self._domain_request_counts: dict[str, int] = defaultdict(int)
        self._startup_warm_stats: dict[str, Any] = {"configured": 0, "completed": 0, "failed": 0}
        self._domain_collections = self._parse_domain_map(settings.domain_collections_json)
        self._domain_graph_dbs = self._parse_domain_map(settings.domain_graph_dbs_json)

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def startup(self):
        """Call once at FastAPI startup — warms models and opens DB connections."""
        loop = asyncio.get_running_loop()
        # Pre-warm embedding model
        await loop.run_in_executor(self._embed_executor, self._load_embed_model)
        # Pre-warm reranker model (avoids 3-5s latency on first query)
        await loop.run_in_executor(self._embed_executor, self.reranker._load)
        if self.settings.query_ner_enabled:
            # Pre-warm NER model for query analysis only when enabled.
            await loop.run_in_executor(
                self._embed_executor,
                lambda: self.analyzer._extract("warmup query"),
            )
        await self.cache.connect()
        await self._warm_startup_queries()
        log.info("RetrievalEngine ready — all models pre-warmed.")
        self._ready = True

    async def shutdown(self):
        await self.cache.close()
        self.vector_retriever.close()
        self.graph_retriever.close()
        log.info("RetrievalEngine shut down.")

    def _load_embed_model(self):
        """Reuse bge-large-en-v1.5 — same model your processor already downloads."""
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        log.info("Loading embedding model for retrieval…")
        self._model = SentenceTransformer(
            self.settings.embedding_model,
            device=self.settings.embedding_device,
        )
        self._model.max_seq_length = 512
        log.info("Embedding model loaded.")

    # ── Main entry point ───────────────────────────────────────────────────

    async def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        t0 = time.perf_counter()
        trace: dict[str, float] = {}
        try:
            strategy = self._resolve_complexity(request)
            collection_name = self._domain_collections.get(request.domain_name, self.settings.weaviate_collection)
            graph_database = self._domain_graph_dbs.get(request.domain_name, self.settings.neo4j_database)

            # 1. Cache
            cache_key = self._cache_key(request)
            if (hit := await self.cache.get(cache_key)) is not None:
                cache_latency_ms = (time.perf_counter() - t0) * 1000
                log.debug("retrieval cache hit: %s", request.query[:60])
                cached = replace(
                    hit,
                    latency_ms=cache_latency_ms,
                    pipeline_trace={"cache_hit_ms": round(cache_latency_ms, 2)} if request.explain else None,
                )
                self._record_cache_hit(cache_latency_ms, request.domain_name)
                return cached
            self._record_cache_miss()

            # 2. Query analysis
            t1 = time.perf_counter()
            analysis: QueryAnalysis = await self.analyzer.analyze(
                request.query, strategy["expand_query"]
            )
            trace["query_analysis_ms"] = (time.perf_counter() - t1) * 1000

            all_queries = [request.query] + analysis.expanded_queries
            precise_lookup = analysis.precise_lookup
            sub_queries = [item for item in analysis.sub_queries if item.lower() != request.query.lower()]

            # 3. Embed (batch all queries in one call)
            t2 = time.perf_counter()
            decomposition_queries = sub_queries[: self.settings.multi_hop_limit]
            staged_queries = all_queries + decomposition_queries
            embeddings = await self._embed_batch(staged_queries)
            primary_emb = embeddings[0]
            trace["embedding_ms"] = (time.perf_counter() - t2) * 1000

            # 4. Parallel retrieval
            t3 = time.perf_counter()
            fetch_k = min(request.top_k * strategy["fetch_multiplier"], 100)
            use_graph = strategy["use_graph"] and not precise_lookup
            use_expansion = strategy["expand_query"] and not precise_lookup

            tasks: list = []
            if strategy["search_mode"] == "vector":
                tasks.append(
                    self.vector_retriever.vector_search(
                        embedding=primary_emb,
                        top_k=fetch_k,
                        filters=request.filters,
                        collection_name=collection_name,
                    )
                )
            else:
                tasks.append(
                    self.vector_retriever.hybrid_search(
                        query=request.query,
                        embedding=primary_emb,
                        top_k=fetch_k,
                        filters=request.filters,
                        alpha=self.settings.hybrid_alpha,
                        collection_name=collection_name,
                    )
                )

            if use_graph:
                tasks.append(
                    self.graph_retriever.retrieve(
                        entities=analysis.entities,
                        top_k=fetch_k // 2,
                        database=graph_database,
                    )
                )
            # Expanded query searches (cap at 2)
            for i, exp_emb in enumerate(embeddings[1:3], start=1):
                if not use_expansion:
                    break
                tasks.append(
                    self.vector_retriever.hybrid_search(
                        query=all_queries[i],
                        embedding=exp_emb,
                        top_k=fetch_k // 2,
                        filters=request.filters,
                        alpha=self.settings.hybrid_alpha,
                        collection_name=collection_name,
                    )
                )
            for offset, sub_query in enumerate(decomposition_queries, start=len(all_queries)):
                tasks.append(
                    self.vector_retriever.hybrid_search(
                        query=sub_query,
                        embedding=embeddings[offset],
                        top_k=max(2, fetch_k // 2),
                        filters=request.filters,
                        alpha=self.settings.hybrid_alpha,
                        collection_name=collection_name,
                    )
                )

            raw = await asyncio.gather(*tasks, return_exceptions=True)
            ranked_lists: list[list[ResultChunk]] = []
            total_candidates = 0
            for res in raw:
                if isinstance(res, Exception):
                    log.warning("partial retrieval failure: %s", res)
                    continue
                filtered = [chunk for chunk in res if _has_named_doc(chunk)]
                ranked_lists.append(filtered)
                total_candidates += len(filtered)
            trace["retrieval_ms"] = (time.perf_counter() - t3) * 1000

            if not ranked_lists:
                total_ms = (time.perf_counter() - t0) * 1000
                trace["total_ms"] = total_ms
                self._record_success(total_ms)
                self._record_trace(trace, request.domain_name)
                return RetrievalResult(
                    query=request.query,
                    expanded_queries=analysis.expanded_queries,
                    sub_queries=sub_queries,
                    chunks=[],
                    total_candidates=0,
                    latency_ms=total_ms,
                    pipeline_trace=trace if request.explain else None,
                    grounding_summary={"grounded": False, "avg_grounding_score": 0.0},
                    quality_summary={"kept_candidates": 0, "dropped_candidates": total_candidates},
                )

            # 5. RRF fusion
            t4 = time.perf_counter()
            fused = _rrf(ranked_lists)[:fetch_k]
            filtered_candidates, quality_summary = _filter_candidates(
                fused,
                query=request.query,
                analysis=analysis,
                quality_min=self.settings.quality_filter_min_score,
                grounding_min=self.settings.grounding_min_score,
                candidate_limit=max(request.top_k, self.settings.prefilter_candidate_limit),
                use_late_interaction=self.settings.late_interaction_enabled,
            )
            trace["fusion_ms"] = (time.perf_counter() - t4) * 1000

            if (
                strategy["use_graph"]
                and analysis.reasoning_mode == "multi_hop"
                and filtered_candidates
                and self.settings.multi_hop_limit > 0
            ):
                t4b = time.perf_counter()
                hop_candidates = await self._multi_hop_candidates(
                    query=request.query,
                    base_chunks=filtered_candidates,
                    collection_name=collection_name,
                    graph_database=graph_database,
                    analysis=analysis,
                    limit=max(2, fetch_k // 2),
                )
                trace["multi_hop_ms"] = (time.perf_counter() - t4b) * 1000
                if hop_candidates:
                    filtered_candidates = _merge_ranked_candidates(filtered_candidates, hop_candidates)

            rerank_candidates = _limit_chunks_per_doc(
                filtered_candidates,
                per_doc_limit=max(1, min(self.settings.max_chunks_per_doc, 2)),
                total_limit=max(request.top_k, self.settings.rerank_candidate_limit),
            )

            # 6. Cross-encoder rerank
            t5 = time.perf_counter()
            should_rerank = strategy["use_rerank"] and not precise_lookup
            if should_rerank and len(rerank_candidates) > 1:
                fused = await self.reranker.rerank(
                    request.query,
                    rerank_candidates,
                    top_k=max(request.top_k, self.settings.rerank_candidate_limit),
                )
            else:
                fused = rerank_candidates
            trace["rerank_ms"] = (time.perf_counter() - t5) * 1000

            # 7. Score filter + top-K
            final = _limit_chunks_per_doc(
                [
                    c for c in fused
                    if c.score >= request.min_score and c.grounding_score >= self.settings.grounding_min_score
                ],
                per_doc_limit=max(1, self.settings.max_chunks_per_doc),
                total_limit=request.top_k,
            )
            if not final:
                final = _limit_chunks_per_doc(
                    fused,
                    per_doc_limit=max(1, self.settings.max_chunks_per_doc),
                    total_limit=request.top_k,
                )

            # 8. Graph enrichment
            t6 = time.perf_counter()
            if use_graph and final:
                await self._enrich(final, graph_database)
            trace["graph_enrich_ms"] = (time.perf_counter() - t6) * 1000

            # 9. Highlight spans
            for chunk in final:
                chunk.highlight_spans = _highlight(chunk.text, request.query)

            total_ms = (time.perf_counter() - t0) * 1000
            trace["total_ms"] = total_ms

            result = RetrievalResult(
                query=request.query,
                expanded_queries=analysis.expanded_queries,
                sub_queries=sub_queries,
                chunks=final,
                total_candidates=total_candidates,
                latency_ms=total_ms,
                pipeline_trace=trace if request.explain else None,
                grounding_summary=summarize_grounding(request.query, final),
                quality_summary=quality_summary,
            )

            await self.cache.set(cache_key, result, ttl=self.settings.cache_ttl_seconds)
            self._record_success(total_ms)
            self._record_trace(trace, request.domain_name)
            log.info("retrieve: %d results in %.0f ms (q=%s)", len(final), total_ms, request.query[:50])
            return result
        except Exception:
            self._record_error()
            raise

    # ── Helpers ────────────────────────────────────────────────────────────

    async def _embed_batch(self, texts: list[str]) -> list:
        prefix = "Represent this sentence for searching relevant passages: "
        prefixed = [prefix + t for t in texts]
        loop = asyncio.get_running_loop()
        import numpy as np
        embeddings = await loop.run_in_executor(
            self._embed_executor,
            lambda: self._model.encode(
                prefixed,
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
        )
        return list(embeddings)

    async def _enrich(self, chunks: list[ResultChunk], database: str | None):
        doc_names = list({c.doc_name for c in chunks})
        try:
            entity_map = await self.graph_retriever.get_related_entities(doc_names, database=database)
            for c in chunks:
                c.graph_context = entity_map.get(c.doc_name, [])[:5]
        except Exception as exc:
            log.warning("graph enrichment failed: %s", exc)

    async def _warm_startup_queries(self) -> None:
        try:
            configured = json.loads(self.settings.startup_warm_queries_json or "[]")
        except Exception:
            configured = []
        if not isinstance(configured, list) or not configured:
            self._startup_warm_stats = {"configured": 0, "completed": 0, "failed": 0}
            return
        self._startup_warm_stats = {"configured": len(configured), "completed": 0, "failed": 0}
        for item in configured:
            if not isinstance(item, dict) or not item.get("query"):
                self._startup_warm_stats["failed"] += 1
                continue
            try:
                await self.retrieve(
                    RetrievalRequest(
                        query=str(item["query"]),
                        domain_name=str(item.get("domain_name", "default")),
                        complexity_level=str(item.get("complexity_level", "complex")),
                        top_k=int(item.get("top_k", self.settings.default_topk)),
                        search_mode=str(item.get("search_mode", "hybrid")),
                    )
                )
                self._startup_warm_stats["completed"] += 1
            except Exception as exc:
                log.warning("startup warm query failed: %s", exc)
                self._startup_warm_stats["failed"] += 1

    async def _multi_hop_candidates(
        self,
        *,
        query: str,
        base_chunks: list[ResultChunk],
        collection_name: str,
        graph_database: str | None,
        analysis: QueryAnalysis,
        limit: int,
    ) -> list[ResultChunk]:
        seed_docs = [chunk.doc_name for chunk in base_chunks[: self.settings.multi_hop_limit]]
        if not seed_docs:
            return []
        entity_map = await self.graph_retriever.get_related_entities(seed_docs, database=graph_database)
        follow_queries: list[str] = []
        query_lower = query.lower()
        for doc_name in seed_docs:
            for entity in entity_map.get(doc_name, []):
                token = str(entity).strip()
                if len(token) <= 2 or token.lower() in query_lower:
                    continue
                follow_queries.append(f"{query} {token}")
                if len(follow_queries) >= self.settings.multi_hop_limit:
                    break
            if len(follow_queries) >= self.settings.multi_hop_limit:
                break
        if not follow_queries:
            return []

        embeddings = await self._embed_batch(follow_queries)
        tasks = [
            self.vector_retriever.hybrid_search(
                query=follow_query,
                embedding=embedding,
                top_k=limit,
                filters={"doc_name": seed_docs},
                alpha=self.settings.hybrid_alpha,
                collection_name=collection_name,
            )
            for follow_query, embedding in zip(follow_queries, embeddings)
        ]
        raw = await asyncio.gather(*tasks, return_exceptions=True)
        hop_chunks: list[ResultChunk] = []
        for res in raw:
            if isinstance(res, Exception):
                continue
            for chunk in res:
                if not _has_named_doc(chunk):
                    continue
                chunk.hop = 1
                _apply_quality(chunk, query, analysis, self.settings.late_interaction_enabled)
                if chunk.quality_score >= self.settings.quality_filter_min_score:
                    hop_chunks.append(chunk)
        return _limit_chunks_per_doc(hop_chunks, per_doc_limit=1, total_limit=limit)

    @staticmethod
    def _parse_domain_map(raw_value: str) -> dict[str, str]:
        try:
            parsed = json.loads(raw_value or "{}")
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except Exception:
            pass
        return {}

    @staticmethod
    def _resolve_complexity(req: RetrievalRequest) -> dict[str, Any]:
        level = (req.complexity_level or "complex").lower()
        if level == "low":
            return {
                "search_mode": "vector",
                "use_graph": False,
                "use_rerank": False,
                "expand_query": False,
                "fetch_multiplier": 2,
            }
        if level == "high":
            return {
                "search_mode": "hybrid",
                "use_graph": False,
                "use_rerank": True,
                "expand_query": False,
                "fetch_multiplier": 3,
            }
        return {
            "search_mode": req.search_mode,
            "use_graph": req.use_graph,
            "use_rerank": req.use_rerank,
            "expand_query": req.expand_query,
            "fetch_multiplier": 4,
        }

    @staticmethod
    def _cache_key(req: RetrievalRequest) -> str:
        payload = json.dumps(
            {"q": req.query, "k": req.top_k, "f": req.filters,
             "g": req.use_graph, "r": req.use_rerank,
             "d": req.domain_name, "c": req.complexity_level,
             "m": req.search_mode},
            sort_keys=True,
        )
        return "ret:" + hashlib.sha256(payload.encode()).hexdigest()[:20]

    def available_domains(self) -> dict[str, dict[str, str]]:
        default_domain = {
            "collection_name": self.settings.weaviate_collection,
            "graph_database": self.settings.neo4j_database,
        }
        domains: dict[str, dict[str, str]] = {"default": default_domain}
        for domain, collection_name in self._domain_collections.items():
            domains.setdefault(domain, default_domain.copy())
            domains[domain]["collection_name"] = collection_name
        for domain, graph_database in self._domain_graph_dbs.items():
            domains.setdefault(domain, default_domain.copy())
            domains[domain]["graph_database"] = graph_database
        return dict(sorted(domains.items()))

    def get_metrics_snapshot(self) -> dict[str, Any]:
        with self._metrics_lock:
            latencies = sorted(self._metrics.recent_latencies_ms)
            avg_latency = (
                sum(self._metrics.recent_latencies_ms) / len(self._metrics.recent_latencies_ms)
                if self._metrics.recent_latencies_ms else 0.0
            )
            p50 = _percentile(latencies, 50.0)
            p95 = _percentile(latencies, 95.0)
            return {
                "ready": self._ready,
                "request_count": self._metrics.request_count,
                "cache_hits": self._metrics.cache_hits,
                "cache_misses": self._metrics.cache_misses,
                "error_count": self._metrics.error_count,
                "last_latency_ms": round(self._metrics.last_latency_ms, 2),
                "avg_latency_ms": round(avg_latency, 2),
                "p50_latency_ms": round(p50, 2),
                "p95_latency_ms": round(p95, 2),
                "cache_hit_rate": round(
                    self._metrics.cache_hits / self._metrics.request_count, 4
                ) if self._metrics.request_count else 0.0,
                "stage_timings_ms": {
                    key: round(sum(values) / len(values), 2) if values else 0.0
                    for key, values in self._stage_latencies.items()
                },
                "cache_backends": self.cache.get_snapshot(),
                "domain_request_counts": dict(sorted(self._domain_request_counts.items())),
                "startup_warm_stats": dict(self._startup_warm_stats),
                "executor_workers": {
                    "embed": self.settings.embed_executor_workers,
                    "reranker": self.settings.reranker_executor_workers,
                    "vector": self.settings.vector_retriever_workers,
                    "graph": self.settings.graph_retriever_workers,
                },
                "configured_domains": self.available_domains(),
            }

    def _record_cache_hit(self, latency_ms: float, domain_name: str) -> None:
        with self._metrics_lock:
            self._metrics.request_count += 1
            self._metrics.cache_hits += 1
            self._metrics.last_latency_ms = latency_ms
            self._metrics.recent_latencies_ms.append(latency_ms)
            self._stage_latencies["cache_hit_ms"].append(latency_ms)
            self._stage_latencies["total_ms"].append(latency_ms)
            self._domain_request_counts[domain_name] += 1

    def _record_cache_miss(self) -> None:
        with self._metrics_lock:
            self._metrics.cache_misses += 1

    def _record_success(self, latency_ms: float) -> None:
        with self._metrics_lock:
            self._metrics.request_count += 1
            self._metrics.last_latency_ms = latency_ms
            self._metrics.recent_latencies_ms.append(latency_ms)

    def _record_error(self) -> None:
        with self._metrics_lock:
            self._metrics.request_count += 1
            self._metrics.error_count += 1

    def _record_trace(self, trace: dict[str, float], domain_name: str) -> None:
        with self._metrics_lock:
            self._domain_request_counts[domain_name] += 1
            for key, value in trace.items():
                if key in self._stage_latencies:
                    self._stage_latencies[key].append(float(value))


def _highlight(text: str, query: str) -> list[tuple[int, int]]:
    import re
    spans = []
    tokens = [t.lower().strip(".,;:!?") for t in query.split() if len(t) > 2]
    lower = text.lower()
    for token in tokens:
        pos = 0
        while (idx := lower.find(token, pos)) != -1:
            spans.append((idx, idx + len(token)))
            pos = idx + 1
    return sorted(spans)


def _limit_chunks_per_doc(
    chunks: list[ResultChunk],
    per_doc_limit: int,
    total_limit: int,
) -> list[ResultChunk]:
    if per_doc_limit <= 0 or total_limit <= 0:
        return []
    counts: dict[str, int] = {}
    selected: list[ResultChunk] = []
    for chunk in chunks:
        doc_count = counts.get(chunk.doc_name, 0)
        if doc_count >= per_doc_limit:
            continue
        counts[chunk.doc_name] = doc_count + 1
        selected.append(chunk)
        if len(selected) >= total_limit:
            break
    return selected


def _has_named_doc(chunk: ResultChunk) -> bool:
    doc_name = (chunk.doc_name or "").strip()
    return bool(doc_name) and doc_name.lower() != "unknown"


def _filter_candidates(
    chunks: list[ResultChunk],
    *,
    query: str,
    analysis: QueryAnalysis,
    quality_min: float,
    grounding_min: float,
    candidate_limit: int,
    use_late_interaction: bool,
) -> tuple[list[ResultChunk], dict[str, float | int]]:
    kept: list[ResultChunk] = []
    dropped = 0
    noisy = 0
    for chunk in chunks:
        _apply_quality(chunk, query, analysis, use_late_interaction)
        is_keep = chunk.quality_score >= quality_min and (
            chunk.grounding_score >= grounding_min or chunk.source == "graph"
        )
        if is_keep:
            kept.append(chunk)
        else:
            dropped += 1
            if "form_or_table_pattern" in chunk.quality_flags:
                noisy += 1
    kept.sort(key=lambda item: (item.quality_score, item.grounding_score, item.score), reverse=True)
    limited = kept[:candidate_limit]
    summary = {
        "kept_candidates": len(limited),
        "dropped_candidates": dropped + max(0, len(kept) - len(limited)),
        "noisy_candidates": noisy,
        "avg_grounding_score": round(
            sum(chunk.grounding_score for chunk in limited) / len(limited), 4
        ) if limited else 0.0,
    }
    return limited, summary


def _apply_quality(
    chunk: ResultChunk,
    query: str,
    analysis: QueryAnalysis,
    use_late_interaction: bool,
) -> None:
    assessed = score_chunk(
        query=query,
        chunk_text=chunk.text,
        section_name=chunk.section_name,
        doc_name=chunk.doc_name,
        entities=analysis.entities,
        keywords=analysis.keywords,
        domain_terms=analysis.domain_terms,
        source=chunk.source,
        hop=chunk.hop,
    )
    late_score = assessed.late_interaction_score if use_late_interaction else assessed.lexical_score
    chunk.grounding_score = assessed.grounding_score
    chunk.quality_score = round(
        max(0.0, min(1.0, assessed.quality_score - assessed.late_interaction_score + late_score)),
        4,
    )
    chunk.quality_flags = assessed.reasons
    chunk.retrieval_signals = {
        "quality_score": chunk.quality_score,
        "grounding_score": assessed.grounding_score,
        "metadata_score": assessed.metadata_score,
        "lexical_score": assessed.lexical_score,
        "late_interaction_score": late_score,
        "noise_penalty": assessed.noise_penalty,
    }


def _merge_ranked_candidates(primary: list[ResultChunk], secondary: list[ResultChunk]) -> list[ResultChunk]:
    merged: dict[str, ResultChunk] = {chunk.id: chunk for chunk in primary}
    for chunk in secondary:
        existing = merged.get(chunk.id)
        if existing is None or (chunk.quality_score, chunk.grounding_score) > (existing.quality_score, existing.grounding_score):
            merged[chunk.id] = chunk
    return sorted(
        merged.values(),
        key=lambda item: (item.quality_score, item.grounding_score, item.score),
        reverse=True,
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    rank = max(0, min(len(values) - 1, round((pct / 100.0) * (len(values) - 1))))
    return float(values[rank])
