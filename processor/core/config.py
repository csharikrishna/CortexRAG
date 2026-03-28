"""Centralised configuration for the document processing pipeline.

Priority order (highest wins):
1. Explicit keyword argument
2. Environment variable
3. .env file value
4. Default value
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, fields  # Added 'fields' to support safe filtering
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSOR_ROOT = Path(__file__).resolve().parents[1]


def resolve(key: str, default: Any = None) -> Any:
    """Resolve config value from env → .env → default."""
    # Env var takes precedence
    value = os.environ.get(key)
    if value is not None:
        return value
    
    # .env fallback (already loaded above)
    value = os.getenv(key)
    return value if value is not None else default


def resolve_path(key: str, default: str | None = None) -> str | None:
    """
    Resolve a path-like setting and normalize relative values against the
    project root instead of the caller's current working directory.
    """
    raw_value = resolve(key, default)
    if raw_value in (None, ""):
        return raw_value

    path_value = Path(str(raw_value)).expanduser()
    if path_value.is_absolute():
        return str(path_value)

    root_candidate = (PROJECT_ROOT / path_value).resolve()
    processor_candidate = (PROCESSOR_ROOT / path_value).resolve()

    if root_candidate.exists():
        return str(root_candidate)
    if processor_candidate.exists():
        return str(processor_candidate)
    return str(root_candidate)


@dataclass
class Settings:
    """Main settings class."""
    # Database
    # SECURITY: NEO4J_PASSWORD is REQUIRED and has NO default.
    # Hardcoding credentials is a security risk—always use environment variables.
    neo4j_uri: str = resolve("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = resolve("NEO4J_USER", "neo4j")
    neo4j_password: str = resolve("NEO4J_PASSWORD", None)
    neo4j_database: str = resolve("NEO4J_DATABASE", "neo4j")
    
    # Weaviate
    weaviate_url: str = resolve("WEAVIATE_URL", "http://localhost:8080")
    weaviate_api_key: Optional[str] = resolve("WEAVIATE_API_KEY")
    collection_name: str = resolve("WEAVIATE_COLLECTION", "DocumentChunk")
    
    # Processing
    input_dir: str = resolve_path("INPUT_DIR", "documents")
    output_dir: str = resolve_path("OUTPUT_DIR", "reports")
    template_path: str = resolve_path("TEMPLATE_PATH")
    chunk_size: int = int(resolve("CHUNK_SIZE", "512"))
    chunk_overlap_sentences: int = int(resolve("CHUNK_OVERLAP_SENTENCES", "1"))
    min_content_words: int = int(resolve("MIN_CONTENT_WORDS", "20"))
    model_name: str = resolve("MODEL_NAME", "BAAI/bge-large-en-v1.5")
    chunk_rewrite_mode: str = resolve("CHUNK_REWRITE_MODE", "rule_based")
    chunk_rewrite_workers: int = int(resolve("CHUNK_REWRITE_WORKERS", "4"))
    chunk_rewrite_max_tokens: int = int(resolve("CHUNK_REWRITE_MAX_TOKENS", "700"))
    chunk_rewrite_timeout_seconds: int = int(resolve("CHUNK_REWRITE_TIMEOUT_SECONDS", "60"))
    min_similarity: float = float(resolve("MIN_SIMILARITY", "0.85"))
    duplicate_min_similarity: float = float(resolve("DUPLICATE_MIN_SIMILARITY", "0.95"))
    cluster_min_similarity: float = float(resolve("CLUSTER_MIN_SIMILARITY", "0.75"))
    max_workers: int = int(resolve("MAX_WORKERS", "4"))
    
    # NEW: Defined as a field to prevent the TypeError in main.py
    skip_neo4j: bool = resolve("SKIP_NEO4J", "false").lower() == "true"


# ---------------- RETRIEVAL SETTINGS (NEW) ----------------
@dataclass
class RetrievalSettings:
    """Retrieval-specific settings."""
    # --- Database connections (needed by retrieval_store.py) ---
    # SECURITY: NEO4J_PASSWORD is REQUIRED and has NO default.
    # Always load credentials from environment variables for security.
    weaviate_url: str = resolve("WEAVIATE_URL", "http://localhost:8081")
    neo4j_uri: str = resolve("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = resolve("NEO4J_USER", "neo4j")
    neo4j_password: str = resolve("NEO4J_PASSWORD", None)
    neo4j_database: str = resolve("NEO4J_DATABASE", "neo4j")

    # --- Cache ---
    redis_url: str = resolve("REDIS_URL", "redis://localhost:6379/0")
    cache_enabled: bool = resolve("CACHE_ENABLED", "true").lower() == "true"
    cache_ttl_seconds: int = int(resolve("CACHE_TTL_SECONDS", "300"))
    cache_db_path: str = resolve_path("RETRIEVAL_CACHE_PATH", "processor/data/retrieval_cache.sqlite")
    singleflight_enabled: bool = resolve("SINGLEFLIGHT_ENABLED", "true").lower() == "true"
    metrics_window_size: int = int(resolve("METRICS_WINDOW_SIZE", "300"))
    startup_warm_queries_json: str = resolve("STARTUP_WARM_QUERIES_JSON", "[]")

    # --- Hybrid search ---
    hybrid_alpha: float = float(resolve("HYBRID_ALPHA", "0.75"))  # 75% vector, 25% BM25
    default_topk: int = int(resolve("DEFAULT_TOPK", "10"))
    max_chunks_per_doc: int = int(resolve("MAX_CHUNKS_PER_DOC", "2"))
    rerank_candidate_limit: int = int(resolve("RERANK_CANDIDATE_LIMIT", "6"))
    prefilter_candidate_limit: int = int(resolve("PREFILTER_CANDIDATE_LIMIT", "14"))
    multi_hop_limit: int = int(resolve("MULTI_HOP_LIMIT", "2"))
    grounding_min_score: float = float(resolve("GROUNDING_MIN_SCORE", "0.24"))
    quality_filter_min_score: float = float(resolve("QUALITY_FILTER_MIN_SCORE", "0.16"))
    late_interaction_enabled: bool = resolve("LATE_INTERACTION_ENABLED", "true").lower() == "true"
    domain_collections_json: str = resolve("DOMAIN_COLLECTIONS_JSON", "{}")
    domain_graph_dbs_json: str = resolve("DOMAIN_GRAPH_DBS_JSON", "{}")

    # --- Models ---
    weaviate_collection: str = resolve("WEAVIATE_COLLECTION", "DocumentChunk")
    embedding_model: str = resolve("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
    embedding_device: str = resolve("EMBEDDING_DEVICE", "cpu")
    reranker_model: str = resolve("RERANKER_MODEL", "BAAI/bge-reranker-base")
    query_ner_enabled: bool = resolve("QUERY_NER_ENABLED", "false").lower() == "true"
    embed_executor_workers: int = int(resolve("EMBED_EXECUTOR_WORKERS", "2"))
    reranker_executor_workers: int = int(resolve("RERANKER_EXECUTOR_WORKERS", "2"))
    vector_retriever_workers: int = int(resolve("VECTOR_RETRIEVER_WORKERS", "4"))
    graph_retriever_workers: int = int(resolve("GRAPH_RETRIEVER_WORKERS", "2"))
    api_contract_version: str = resolve("API_CONTRACT_VERSION", "2026-03-phase3")


def get_settings(overrides: Optional[Dict[str, Any]] = None) -> Settings:
    """
    Get Settings instance with safety filtering.
    Only allows keys that are explicitly defined in the Settings dataclass.
    
    SECURITY: Validates that NEO4J_PASSWORD is set (no empty defaults allowed).
    """
    overrides = overrides or {}
    # Get all valid field names from the Settings dataclass
    valid_keys = {f.name for f in fields(Settings)}
    # Only keep overrides that are actually defined in the Settings dataclass
    filtered_overrides = {k: v for k, v in overrides.items() if k in valid_keys}
    
    settings = Settings(**filtered_overrides)
    
    # SECURITY: Enforce that NEO4J_PASSWORD is set
    if not settings.neo4j_password:
        raise ValueError(
            "NEO4J_PASSWORD environment variable is required and cannot be empty. "
            "Set it before running the application: export NEO4J_PASSWORD='your_password'"
        )
    
    return settings


def get_retrieval_settings(overrides: Optional[Dict[str, Any]] = None) -> RetrievalSettings:
    """Get RetrievalSettings instance with safety filtering.
    
    SECURITY: Validates that NEO4J_PASSWORD is set (no empty defaults allowed).
    """
    overrides = overrides or {}
    valid_keys = {f.name for f in fields(RetrievalSettings)}
    filtered_overrides = {k: v for k, v in overrides.items() if k in valid_keys}
    
    settings = RetrievalSettings(**filtered_overrides)
    
    # SECURITY: Enforce that NEO4J_PASSWORD is set
    if not settings.neo4j_password:
        raise ValueError(
            "NEO4J_PASSWORD environment variable is required and cannot be empty. "
            "Set it before running the application: export NEO4J_PASSWORD='your_password'"
        )
    
    return settings
