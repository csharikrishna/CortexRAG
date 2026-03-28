"""
processor/databases/reset_collection.py
=========================================
One-time script: drops the existing DocumentChunk collection and recreates
it with BM25 inverted index enabled.

Run this ONCE if you already have an existing collection without BM25:
    docker-compose exec api python databases/reset_collection.py

Then re-ingest your documents via the normal pipeline.

WARNING: This deletes all existing vectors. Re-ingestion is required.
Your Neo4j graph data is NOT affected.
"""

import os
import sys

from weaviate import connect_to_custom
import weaviate.classes.config as wc

WEAVIATE_URL        = os.getenv("WEAVIATE_URL",        "http://weaviate:8080")
COLLECTION_NAME     = os.getenv("WEAVIATE_COLLECTION", "DocumentChunk")


def main():
    url  = WEAVIATE_URL
    host = url.split("://")[-1].split(":")[0]
    port_str = url.split("://")[-1].split(":")[-1].split("/")[0]
    port = int(port_str) if port_str.isdigit() else 8080

    print(f"Connecting to Weaviate at {url}…")
    with connect_to_custom(
        http_host=host, http_port=port, http_secure=url.startswith("https"),
        grpc_host=host, grpc_port=50051, grpc_secure=False,
    ) as client:

        if client.collections.exists(COLLECTION_NAME):
            print(f"Deleting collection '{COLLECTION_NAME}'…")
            client.collections.delete(COLLECTION_NAME)
            print("Deleted.")
        else:
            print(f"Collection '{COLLECTION_NAME}' does not exist — nothing to delete.")

        print(f"Creating collection '{COLLECTION_NAME}' with BM25 + HNSW…")
        client.collections.create(
            name=COLLECTION_NAME,
            vectorizer_config=wc.Configure.Vectorizer.none(),
            inverted_index_config=wc.Configure.inverted_index(
                bm25_b=0.75,
                bm25_k1=1.2,
                index_null_state=False,
                index_property_length=False,
            ),
            properties=[
                wc.Property(name="chunk_id",     data_type=wc.DataType.TEXT,
                            index_filterable=True,  index_searchable=False,
                            tokenization=wc.Tokenization.FIELD),
                wc.Property(name="doc_name",      data_type=wc.DataType.TEXT,
                            index_filterable=True,  index_searchable=False,
                            tokenization=wc.Tokenization.FIELD),
                wc.Property(name="page",          data_type=wc.DataType.INT,
                            index_filterable=True,  index_searchable=False),
                wc.Property(name="section_name",  data_type=wc.DataType.TEXT,
                            index_filterable=True,  index_searchable=True,
                            tokenization=wc.Tokenization.WORD),
                wc.Property(name="section_path",  data_type=wc.DataType.TEXT,
                            index_filterable=False, index_searchable=False,
                            skip_vectorization=True),
                wc.Property(name="text",          data_type=wc.DataType.TEXT,
                            index_filterable=False, index_searchable=True,
                            tokenization=wc.Tokenization.WORD,
                            skip_vectorization=True),
                wc.Property(name="cluster_id",    data_type=wc.DataType.INT,
                            index_filterable=False, index_searchable=False),
                wc.Property(name="match_pct",     data_type=wc.DataType.NUMBER,
                            index_filterable=False, index_searchable=False),
                wc.Property(name="is_duplicate",  data_type=wc.DataType.BOOL,
                            index_filterable=True,  index_searchable=False),
            ],
        )
        print(f"Collection '{COLLECTION_NAME}' created successfully.")
        print()
        print("Next step: re-ingest your documents via the normal processing pipeline.")
        print("Your Neo4j graph data is untouched and does not need to be rebuilt.")


if __name__ == "__main__":
    main()