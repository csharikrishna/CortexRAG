"""
retrieval/retrieval_store.py
=============================
Thin retrieval wrappers over your existing database connections.

WeaviateRetriever  — hybrid search using your existing collection schema.
                     (chunk_id, doc_name, page, section_name, text)

Neo4jRetriever     — entity-seeded lookup via your existing graph:
                     (Document)-[:HAS_SECTION]->(Section)-[:HAS_FIELD]->(Field)

Both use persistent pooled connections for sub-second query latency.
"""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np

from core.config import RetrievalSettings
from core.logger import log

if TYPE_CHECKING:
    from retrieval.engine import ResultChunk


# ─────────────────────────────────────────────────────────────────────────────
#  Weaviate
# ─────────────────────────────────────────────────────────────────────────────

class WeaviateRetriever:

    def __init__(self, settings: RetrievalSettings):
        self.settings = settings
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, settings.vector_retriever_workers),
            thread_name_prefix="weaviate_ret",
        )
        self._client = None
        self._lock = threading.Lock()

    # ── Connection pool ───────────────────────────────────────────────────

    def _get_client(self):
        """Lazy-init a persistent Weaviate client (thread-safe)."""
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is not None:
                return self._client
            from weaviate import connect_to_custom

            url = self.settings.weaviate_url
            host = url.split("://")[-1].split(":")[0]
            port_str = url.split("://")[-1].split(":")[-1].split("/")[0]
            port = int(port_str) if port_str.isdigit() else 8080

            self._client = connect_to_custom(
                http_host=host, http_port=port, http_secure=url.startswith("https"),
                grpc_host=host, grpc_port=50051, grpc_secure=False,
            )
            log.info("Weaviate retriever connected to %s", url)
            return self._client

    def close(self):
        """Cleanly shut down the pooled connection."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    # ── Search ────────────────────────────────────────────────────────────

    async def hybrid_search(
        self,
        query: str,
        embedding: np.ndarray,
        top_k: int,
        filters: dict[str, Any],
        alpha: float,
        collection_name: str | None = None,
    ) -> list["ResultChunk"]:
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(
                self._executor,
                lambda: self._search_sync(query, embedding, top_k, filters, alpha, collection_name),
            )
        except Exception as exc:
            log.warning("Weaviate hybrid search failed: %s", exc)
            raise

    async def vector_search(
        self,
        embedding: np.ndarray,
        top_k: int,
        filters: dict[str, Any],
        collection_name: str | None = None,
    ) -> list["ResultChunk"]:
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(
                self._executor,
                lambda: self._vector_search_sync(embedding, top_k, filters, collection_name),
            )
        except Exception as exc:
            log.warning("Weaviate vector search failed: %s", exc)
            raise

    def _search_sync(self, query, embedding, top_k, filters, alpha, collection_name):
        from retrieval.engine import ResultChunk   # late import — avoids circular
        import weaviate.classes as wvc

        client = self._get_client()
        col = client.collections.get(collection_name or self.settings.weaviate_collection)

        wfilters = _build_weaviate_filters(filters, wvc) if filters else None

        resp = col.query.hybrid(
            query=query,
            vector=embedding.tolist(),
            alpha=alpha,
            limit=top_k,
            return_metadata=wvc.query.MetadataQuery(score=True),
            filters=wfilters,
            return_properties=["chunk_id", "doc_name", "page", "section_name", "text"],
        )

        # Build results immediately while the connection is still live
        results = [
            ResultChunk(
                id=obj.properties.get("chunk_id", str(obj.uuid)),
                text=obj.properties.get("text", ""),
                doc_name=obj.properties.get("doc_name", ""),
                section_name=obj.properties.get("section_name", ""),
                page=obj.properties.get("page"),
                score=obj.metadata.score if obj.metadata else 0.0,
                source="vector",
            )
            for obj in resp.objects
        ]
        return results

    def _vector_search_sync(self, embedding, top_k, filters, collection_name):
        from retrieval.engine import ResultChunk
        import weaviate.classes as wvc

        client = self._get_client()
        col = client.collections.get(collection_name or self.settings.weaviate_collection)

        wfilters = _build_weaviate_filters(filters, wvc) if filters else None

        resp = col.query.near_vector(
            near_vector=embedding.tolist(),
            limit=top_k,
            filters=wfilters,
            return_metadata=wvc.query.MetadataQuery(distance=True),
            return_properties=["chunk_id", "doc_name", "page", "section_name", "text"],
        )

        return [
            ResultChunk(
                id=obj.properties.get("chunk_id", str(obj.uuid)),
                text=obj.properties.get("text", ""),
                doc_name=obj.properties.get("doc_name", ""),
                section_name=obj.properties.get("section_name", ""),
                page=obj.properties.get("page"),
                score=max(0.0, 1.0 - float(obj.metadata.distance)) if obj.metadata else 0.0,
                source="vector",
            )
            for obj in resp.objects
        ]


# ─────────────────────────────────────────────────────────────────────────────
#  Neo4j
# ─────────────────────────────────────────────────────────────────────────────

class Neo4jRetriever:

    def __init__(self, settings: RetrievalSettings):
        self.settings = settings
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, settings.graph_retriever_workers),
            thread_name_prefix="neo4j_ret",
        )
        self._driver = None
        self._lock = threading.Lock()

    # ── Connection pool ───────────────────────────────────────────────────

    def _get_driver(self):
        """Lazy-init a persistent Neo4j driver (thread-safe, connection-pooled)."""
        if self._driver is not None:
            return self._driver
        with self._lock:
            if self._driver is not None:
                return self._driver
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
            log.info("Neo4j retriever connected to %s", self.settings.neo4j_uri)
            return self._driver

    def close(self):
        """Cleanly shut down the pooled driver."""
        if self._driver is not None:
            try:
                self._driver.close()
            except Exception:
                pass
            self._driver = None

    # ── Entity retrieval ──────────────────────────────────────────────────

    async def retrieve(self, entities: list[str], top_k: int, database: str | None = None) -> list["ResultChunk"]:
        if not entities:
            return []
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(
                self._executor, lambda: self._retrieve_sync(entities, top_k, database)
            )
        except Exception as exc:
            log.warning("Neo4j retrieval failed: %s", exc)
            return []

    def _retrieve_sync(self, entities, top_k, database):
        from retrieval.engine import ResultChunk

        driver = self._get_driver()
        with driver.session(database=database or self.settings.neo4j_database) as session:
            rows = session.run("""
                MATCH (d:Document)-[:HAS_SECTION]->(s:Section)-[:HAS_FIELD]->(f:Field)
                WHERE any(ent IN $entities
                    WHERE toLower(f.value) CONTAINS toLower(ent)
                       OR toLower(s.name)  CONTAINS toLower(ent))
                RETURN DISTINCT
                    d.name  AS doc_name,
                    s.name  AS section_name,
                    f.name  AS field_name,
                    f.value AS field_value
                LIMIT $limit
            """, entities=entities, limit=top_k).data()
        return [
            ResultChunk(
                id=f"neo4j-{r['doc_name']}-{r['section_name']}-{i}",
                text=f"{r.get('field_name','')}: {r.get('field_value','')}",
                doc_name=r["doc_name"],
                section_name=r["section_name"],
                page=None,
                score=1.0,
                source="graph",
            )
            for i, r in enumerate(rows)
        ]

    # ── Graph enrichment ──────────────────────────────────────────────────

    async def get_related_entities(self, doc_names: list[str], database: str | None = None) -> dict[str, list[str]]:
        if not doc_names:
            return {}
        loop = asyncio.get_event_loop()
        try:
            return await loop.run_in_executor(
                self._executor, lambda: self._enrich_sync(doc_names, database)
            )
        except Exception as exc:
            log.warning("Neo4j enrichment failed: %s", exc)
            return {}

    def _enrich_sync(self, doc_names, database):
        driver = self._get_driver()
        result_map: dict[str, list[str]] = {}
        with driver.session(database=database or self.settings.neo4j_database) as session:
            for rec in session.run("""
                MATCH (d:Document)-[:HAS_SECTION]->(s:Section)-[:HAS_FIELD]->(f:Field)
                WHERE d.name IN $doc_names AND f.value IS NOT NULL
                RETURN d.name AS doc_name, collect(DISTINCT f.value)[0..8] AS values
            """, doc_names=doc_names).data():
                result_map[rec["doc_name"]] = [v for v in rec["values"] if v]
        return result_map


def _build_weaviate_filters(filters: dict[str, Any], wvc) -> Any:
    combined = None
    for key, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            values = [item for item in value if item not in (None, "")]
            if not values:
                continue
            current = wvc.query.Filter.by_property(key).equal(values[0])
            for item in values[1:]:
                current = current | wvc.query.Filter.by_property(key).equal(item)
        else:
            current = wvc.query.Filter.by_property(key).equal(value)
        combined = current if combined is None else combined & current
    return combined
