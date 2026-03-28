"""
processor/databases/weaviate_store.py  (COMPLETE REPLACEMENT)
=============================================================
Identical to your original — only ensure_collection() is updated to
add BM25 inverted index config so hybrid search works correctly.

The ONE change is: `inverted_index_config=wc.Configure.inverted_index(...)` 
added to `client.collections.create()`.

If the collection already exists with the old schema, run the reset script:
  python databases/reset_collection.py
Then re-ingest your documents.
"""

from __future__ import annotations

import logging
from typing import List

import weaviate
import weaviate.classes.config as wc
from weaviate.util import generate_uuid5

from core.logger import log
from indexing.chunking import Chunk


def get_weaviate_client(weaviate_url: str, api_key: str | None = None) -> weaviate.WeaviateClient:
    """Initialize and return a Weaviate v4 connected client."""
    logging.getLogger("httpx").setLevel(logging.WARNING)

    headers = {}
    if api_key:
        headers["X-OpenAI-Api-Key"] = api_key

    try:
        from weaviate import connect_to_custom

        host = weaviate_url.split("://")[-1].split(":")[0]
        port_str = weaviate_url.split("://")[-1].split(":")[-1].split("/")[0]
        port = int(port_str) if port_str.isdigit() else 8080
        secure = weaviate_url.startswith("https")

        client = connect_to_custom(
            http_host=host,
            http_port=port,
            http_secure=secure,
            grpc_host=host,
            grpc_port=50051,
            grpc_secure=secure,
            headers=headers,
        )
        return client
    except Exception as e:
        log.error("Failed to connect to Weaviate at %s: %s", weaviate_url, e)
        raise


def ensure_collection(client: weaviate.WeaviateClient, collection_name: str) -> None:
    """
    Ensure the target collection exists with the correct schema.

    CHANGE vs original: added inverted_index_config for BM25 hybrid search.
    If the collection already exists this is a no-op (existing data preserved).
    """
    if client.collections.exists(collection_name):
        return

    log.info("Creating Weaviate collection: %s", collection_name)
    client.collections.create(
        name=collection_name,
        vectorizer_config=wc.Configure.Vectorizer.none(),

        # ── NEW: BM25 configuration for hybrid search ─────────────────────
        # Without this, the BM25 half of hybrid search scores everything 0.
        inverted_index_config=wc.Configure.inverted_index(
            bm25_b=0.75,     # length normalisation (0=none, 1=full)
            bm25_k1=1.2,     # term saturation (typical range 1.0–2.0)
            index_null_state=False,
            index_property_length=False,
        ),
        # ─────────────────────────────────────────────────────────────────

        properties=[
            wc.Property(
                name="chunk_id",
                data_type=wc.DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=wc.Tokenization.FIELD,
            ),
            wc.Property(
                name="doc_name",
                data_type=wc.DataType.TEXT,
                index_filterable=True,
                index_searchable=False,
                tokenization=wc.Tokenization.FIELD,
            ),
            wc.Property(
                name="page",
                data_type=wc.DataType.INT,
                index_filterable=True,
                index_searchable=False,
            ),
            wc.Property(
                name="section_name",
                data_type=wc.DataType.TEXT,
                index_filterable=True,
                index_searchable=True,          # BM25 searchable
                tokenization=wc.Tokenization.WORD,
            ),
            wc.Property(
                name="section_path",
                data_type=wc.DataType.TEXT,
                index_filterable=False,
                index_searchable=False,
                skip_vectorization=True,
            ),
            wc.Property(
                name="text",
                data_type=wc.DataType.TEXT,
                index_filterable=False,
                index_searchable=True,          # BM25 searchable
                tokenization=wc.Tokenization.WORD,
                skip_vectorization=True,        # we supply our own vectors
            ),
            wc.Property(
                name="cluster_id",
                data_type=wc.DataType.INT,
                index_filterable=False,
                index_searchable=False,
            ),
            wc.Property(
                name="match_pct",
                data_type=wc.DataType.NUMBER,
                index_filterable=False,
                index_searchable=False,
            ),
            wc.Property(
                name="is_duplicate",
                data_type=wc.DataType.BOOL,
                index_filterable=True,
                index_searchable=False,
            ),
            wc.Property(
                name="category",
                data_type=wc.DataType.TEXT,
                index_filterable=True,
                index_searchable=True,
                tokenization=wc.Tokenization.FIELD,
            ),
            wc.Property(
                name="category_confidence",
                data_type=wc.DataType.NUMBER,
                index_filterable=False,
                index_searchable=False,
            ),
            wc.Property(
                name="category_keywords",
                data_type=wc.DataType.TEXT_ARRAY,
                index_filterable=False,
                index_searchable=True,
                tokenization=wc.Tokenization.WORD,
            ),
            wc.Property(
                name="category_summary",
                data_type=wc.DataType.TEXT,
                index_filterable=False,
                index_searchable=True,
                tokenization=wc.Tokenization.WORD,
            ),
        ],
    )
    log.info("Collection '%s' created with BM25 + HNSW hybrid schema.", collection_name)


def store_in_weaviate(
    chunks: List[Chunk],
    weaviate_url: str,
    collection_name: str,
    api_key: str | None = None,
) -> None:
    """
    Store chunks and their embeddings into Weaviate.
    Unchanged from your original except it calls the updated ensure_collection().
    """
    to_insert = [c for c in chunks if c.embedding is not None and not c.is_duplicate]
    if not to_insert:
        log.info("No valid chunks to insert into Weaviate.")
        return

    log.info("Connecting to Weaviate at %s …", weaviate_url)
    try:
        with get_weaviate_client(weaviate_url, api_key) as client:
            ensure_collection(client, collection_name)
            col = client.collections.get(collection_name)

            log.info("Inserting %d object(s) into '%s' …", len(to_insert), collection_name)

            with col.batch.dynamic() as batch:
                for c in to_insert:
                    obj_uuid = generate_uuid5(c.id)
                    props = {
                        "chunk_id":     c.id,
                        "doc_name":     c.doc_name,
                        "page":         c.page,
                        "section_name": c.section_name,
                        "section_path": c.section_path,
                        "text":         c.normalized_text or c.text,
                        "cluster_id":   c.cluster_id or 0,
                        "match_pct":    float(c.match_pct or 0.0),
                        "is_duplicate": c.is_duplicate,
                        "category":     c.category,
                        "category_confidence": float(c.category_confidence or 0.0),
                        "category_keywords":   c.category_keywords,
                        "category_summary":    c.category_summary,
                    }
                    batch.add_object(
                        properties=props,
                        vector=c.embedding.tolist(),
                        uuid=obj_uuid,
                    )

            failed = col.batch.failed_objects if hasattr(col.batch, "failed_objects") else []
            if failed:
                log.warning("Weaviate: %d inserts failed.", len(failed))
            else:
                log.info("Successfully pushed %d objects to Weaviate.", len(to_insert))

    except Exception as e:
        log.error("Weaviate storage failed: %s", e)
        raise
