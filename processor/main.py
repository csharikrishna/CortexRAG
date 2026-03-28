"""
main.py
=======
Dual-mode pipeline:

LOCAL MODE  (no DOC_FILE env var):
    Runs similarity pipeline on all docs in input_dir.
    Use: python main.py --input_dir ../documents --output_dir ../reports

WORKER MODE (DOC_FILE env var set):
    Processes a single file: chunk + embed + store in Weaviate.
    Metadata extraction is handled separately by metadata_pipeline.py.
    Similarity and reporting handled by merger.py after all workers complete.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import traceback
from typing import Any, Dict

from core.config import get_settings
from core.logger import log
from databases.graphdb import Neo4jGraph
from databases.weaviate_store import store_in_weaviate
from indexing.chunking import Chunk, chunk_document_file, collect_chunks, load_template
from indexing.embedding import embed_chunks
from indexing.reporting import (
    build_pairwise_similarity_report,
    build_similarity_pairs,
)
from indexing.similarity import (
    assign_cross_document_clusters,
    compute_match_percentages,
    detect_duplicates,
)
from utils.chunk_classifier import apply_document_classification
def mark_job(status: str, report_file: str | None = None):
    """Updates the SQLite job database for worker monitoring."""
    db_path = "/app/data/jobs.db"
    if not os.path.exists(db_path):
        return
    try:
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE jobs SET status=?, report_file=? WHERE job_id=?",
            (status, report_file, os.environ.get("JOB_ID")),
        )
        conn.commit()
        conn.close()
    except Exception as exc:
        log.error(f"DB update error: {exc}")


def _push_similarity_to_neo4j(
    chunks: list[Chunk],
    settings: Any,
    metadata_results: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Builds document structure and similarity edges in Neo4j."""
    doc_chunks: dict[str, list[Chunk]] = {}
    metadata_results = metadata_results or {}
    for chunk in chunks:
        doc_chunks.setdefault(chunk.doc_name, []).append(chunk)

    pair_results = build_similarity_pairs(chunks, settings.min_similarity)

    with Neo4jGraph(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    ) as graph:
        for doc_name, doc_level_chunks in doc_chunks.items():
            doc_meta = metadata_results.get(doc_name, {})
            document_info = doc_meta.get("document_info", {})
            sections_dict: dict[str, Any] = {}
            for chunk in doc_level_chunks:
                if chunk.section_name not in sections_dict:
                    sections_dict[chunk.section_name] = chunk.text
                else:
                    sections_dict[chunk.section_name] += "\n" + chunk.text

            references = doc_meta.get("references")
            if isinstance(references, list) and references:
                sections_dict["references"] = references

            result = {
                "_meta": {
                    "source_file": doc_name,
                    "template_id": document_info.get("template_id"),
                    "template_ver": document_info.get("template_ver"),
                    "total_pages": document_info.get("total_pages"),
                    "total_blocks": document_info.get("total_blocks"),
                    "category": doc_level_chunks[0].category if doc_level_chunks else "",
                    "category_confidence": doc_level_chunks[0].category_confidence if doc_level_chunks else 0.0,
                    "category_keywords": doc_level_chunks[0].category_keywords if doc_level_chunks else [],
                    "category_summary": doc_level_chunks[0].category_summary if doc_level_chunks else "",
                },
                "sections": sections_dict,
            }
            graph.push_document(result)

        if pair_results:
            graph.push_similarity(pair_results)
            log.info("Neo4j: pushed %d similarity pair(s)", len(pair_results))


def run_similarity_pipeline(
    overrides: Dict[str, Any],
    metadata_results: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Handles embedding, duplicate detection, and Weaviate storage."""
    settings = get_settings(overrides)
    log.info("Starting Similarity Indexing Pipeline ...")

    if not settings.input_dir or not os.path.isdir(settings.input_dir):
        log.error("Input directory %s not found.", settings.input_dir)
        return

    os.makedirs(settings.output_dir, exist_ok=True)

    batch_id = os.environ.get("BATCH_ID", "")
    output_path = os.path.join(
        settings.output_dir,
        f"similarity_report_{batch_id}.xlsx" if batch_id else "similarity_report.xlsx",
    )

    template = load_template(settings.template_path)

    log.info("Step 1/6: Collecting chunks ...")
    chunks = collect_chunks(
        input_dir=settings.input_dir,
        chunk_size=settings.chunk_size,
        min_content_words=settings.min_content_words,
        overlap_sentences=settings.chunk_overlap_sentences,
        template=template,
        max_workers=settings.max_workers,
    )

    if not chunks:
        log.error("No chunks found.")
        return

    apply_document_classification(chunks)

    log.info("Step 2/6: Embedding chunks ...")
    embed_chunks(
        chunks,
        settings.model_name,
        rewrite_mode=settings.chunk_rewrite_mode,
        rewrite_workers=settings.chunk_rewrite_workers,
        rewrite_max_tokens=settings.chunk_rewrite_max_tokens,
        rewrite_timeout_seconds=settings.chunk_rewrite_timeout_seconds,
    )

    log.info("Step 3/6: Similarity & Clustering ...")
    detect_duplicates(chunks, settings.duplicate_min_similarity, settings.min_content_words)
    compute_match_percentages(
        chunks,
        settings.min_similarity,
        True,
        settings.min_content_words,
        skip_duplicates=True,
    )
    assign_cross_document_clusters(
        chunks,
        settings.cluster_min_similarity,
        settings.min_content_words,
    )

    log.info("Step 4/6: Weaviate Storage ...")
    groups: dict[str, list] = {}
    for chunk in chunks:
        cat = chunk.category if chunk.category else "default"
        if cat == "default":
            c_name = settings.collection_name
        else:
            c_name = f"{cat.title()}Chunk"
        if c_name not in groups:
            groups[c_name] = []
        groups[c_name].append(chunk)

    for c_name, group_chunks in groups.items():
        log.info("Storing %d chunks in Weaviate collection: %s", len(group_chunks), c_name)
        store_in_weaviate(
            group_chunks,
            settings.weaviate_url,
            c_name,
            settings.weaviate_api_key,
        )

    log.info("Step 5/6: Neo4j Storage ...")
    if not settings.skip_neo4j:
        try:
            _push_similarity_to_neo4j(chunks, settings, metadata_results)
        except Exception as exc:
            log.error("Neo4j similarity push failed: %s", str(exc))

    log.info("Step 6/6: Excel Reporting ...")
    build_pairwise_similarity_report(
        chunks,
        output_path,
        settings.min_similarity,
        settings.min_content_words,
    )


def parse_args() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--template", default=None)
    parser.add_argument("--weaviate_url", default=None)
    parser.add_argument("--weaviate_class", default=None)
    parser.add_argument("--skip_neo4j", action="store_true")

    args, _ = parser.parse_known_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None}

    if "template" in overrides:
        overrides["template_path"] = overrides.pop("template")
    if "weaviate_class" in overrides:
        overrides["collection_name"] = overrides.pop("weaviate_class")

    return overrides


def main() -> None:
    overrides = parse_args()
    log.info("=" * 60)

    doc_file = os.environ.get("DOC_FILE")

    try:
        if doc_file:
            log.info(f"Doc-Background Processing - WORKER MODE: {doc_file}")

            settings = get_settings(overrides)
            template = load_template(settings.template_path)
            chunks = chunk_document_file(
                fpath=os.path.join(settings.input_dir, doc_file),
                input_dir=settings.input_dir,
                chunk_size=settings.chunk_size,
                min_content_words=settings.min_content_words,
                overlap_sentences=settings.chunk_overlap_sentences,
                template=template,
            )

            if chunks:
                apply_document_classification(chunks)
                log.info(f"Embedding and storing {len(chunks)} chunks...")
                embed_chunks(
                    chunks,
                    settings.model_name,
                    rewrite_mode=settings.chunk_rewrite_mode,
                    rewrite_workers=settings.chunk_rewrite_workers,
                    rewrite_max_tokens=settings.chunk_rewrite_max_tokens,
                    rewrite_timeout_seconds=settings.chunk_rewrite_timeout_seconds,
                )
                # Route chunks to appropriate collections based on their categories
                groups: dict[str, list] = {}
                for chunk in chunks:
                    cat = chunk.category if chunk.category else "default"
                    if cat == "default":
                        c_name = settings.collection_name
                    else:
                        c_name = f"{cat.title()}Chunk"
                    if c_name not in groups:
                        groups[c_name] = []
                    groups[c_name].append(chunk)

                for c_name, group_chunks in groups.items():
                    log.info(f"Storing {len(group_chunks)} chunks in Weaviate collection: {c_name}")
                    store_in_weaviate(
                        group_chunks,
                        settings.weaviate_url,
                        c_name,
                        settings.weaviate_api_key,
                    )
                
                mark_job("COMPLETED")
            else:
                log.error(f"No chunks found for {doc_file}")
                mark_job("FAILED")

        else:
            log.info("Doc-Background Processing - LOCAL MODE")
            run_similarity_pipeline(overrides)
            log.info("Pipeline complete. Report saved to output_dir.")

    except Exception as exc:
        log.error(f"Pipeline failed: {exc}\n{traceback.format_exc()}")
        if doc_file:
            mark_job("FAILED")

    log.info("=" * 60)
    log.info("Done.")


if __name__ == "__main__":
    main()
