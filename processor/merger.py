"""
merger.py
=========
Merger container — runs after all per-file workers complete.
Pulls chunks from Weaviate, runs similarity + clustering, writes Excel report.
"""

from __future__ import annotations

import os
import traceback
import sqlite3

from core.logger import log
from core.config import get_settings

from indexing.chunking import load_template, collect_chunks
from indexing.embedding import embed_chunks
from indexing.similarity import (
    detect_duplicates,
    compute_match_percentages,
    assign_cross_document_clusters,
)
from indexing.reporting import (
    build_pairwise_similarity_report,
    build_similarity_pairs,
)
from databases.graphdb import Neo4jGraph
from indexing.chunking import Chunk
from utils.chunk_classifier import apply_document_classification


# ─────────────────────────────────────────────────────────────────────────────
# DB UPDATER
# ─────────────────────────────────────────────────────────────────────────────

def mark_batch_report(batch_id: str, report_filename: str):
    db_path = "/app/data/jobs.db"
    if not os.path.exists(db_path):
        return
    try:
        conn = sqlite3.connect(db_path)
        conn.execute(
            "UPDATE jobs SET report_file=? WHERE batch_id=?",
            (report_filename, batch_id)
        )
        conn.commit()
        conn.close()
        log.info("DB updated: batch %s → %s", batch_id, report_filename)
    except Exception as e:
        log.error("DB update error: %s", str(e))


def _push_similarity_to_neo4j(chunks, settings) -> None:
    from databases.graphdb import Neo4jGraph
    doc_chunks: dict[str, list[Chunk]] = {}
    for c in chunks:
        doc_chunks.setdefault(c.doc_name, []).append(c)

    pair_results = build_similarity_pairs(chunks, settings.min_similarity)

    with Neo4jGraph(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    ) as graph:
        for doc_name, doc_c in doc_chunks.items():
            sections = [
                {
                    "name":     c.section_name,
                    "fields":   {},
                    "entries":  [],
                    "headings": [],
                    "raw_text": c.text,
                    "chunk_id": c.id,
                }
                for c in doc_c
            ]
            result = {
                "document_info": {
                    "document_name": doc_name,
                    "category": doc_c[0].category if doc_c else "",
                    "category_confidence": doc_c[0].category_confidence if doc_c else 0.0,
                    "category_keywords": doc_c[0].category_keywords if doc_c else [],
                    "category_summary": doc_c[0].category_summary if doc_c else "",
                },
                "sections":      sections,
                "references":    [],
            }
            graph.push_document(result)

        if pair_results:
            graph.push_similarity(pair_results)
            log.info("Neo4j: pushed %d similarity pair(s)", len(pair_results))


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    settings = get_settings()

    batch_id   = os.environ.get("BATCH_ID", "unknown")
    batch_files = os.environ.get("BATCH_FILES", "")
    allowed    = set(batch_files.split(",")) if batch_files else None

    log.info("=" * 60)
    log.info("Merger started for batch: %s", batch_id)
    log.info("Files: %s", batch_files)
    log.info("=" * 60)

    try:
        template = load_template(settings.template_path)

        log.info("Step 1/5: Collecting chunks ...")
        chunks = collect_chunks(
            input_dir=settings.input_dir,
            chunk_size=settings.chunk_size,
            min_content_words=settings.min_content_words,
            overlap_sentences=settings.chunk_overlap_sentences,
            template=template,
            max_workers=settings.max_workers,
        )

        if allowed and chunks:
            chunks = [c for c in chunks if c.doc_name in allowed]
            log.info("Filtered to %d chunks for batch", len(chunks))

        if not chunks:
            log.error("No chunks found for batch %s", batch_id)
            return

        apply_document_classification(chunks)

        log.info("Step 2/5: Embedding chunks ...")
        embed_chunks(
            chunks,
            settings.model_name,
            rewrite_mode=settings.chunk_rewrite_mode,
            rewrite_workers=settings.chunk_rewrite_workers,
            rewrite_max_tokens=settings.chunk_rewrite_max_tokens,
            rewrite_timeout_seconds=settings.chunk_rewrite_timeout_seconds,
        )

        log.info("Step 3/5: Similarity & Clustering ...")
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

        log.info("Step 4/5: Neo4j similarity push ...")
        if not settings.skip_neo4j:
            try:
                _push_similarity_to_neo4j(chunks, settings)
            except Exception as e:
                log.error("Neo4j push failed: %s", str(e))

        log.info("Step 5/5: Excel Reporting ...")
        os.makedirs(settings.output_dir, exist_ok=True)
        report_filename = f"report_{batch_id}.xlsx"
        output_path = os.path.join(settings.output_dir, report_filename)
        build_pairwise_similarity_report(
            chunks,
            output_path,
            settings.min_similarity,
            settings.min_content_words,
        )

        mark_batch_report(batch_id, report_filename)
        log.info("Merger complete! Report: %s", report_filename)

    except Exception as e:
        log.error("Merger failed: %s\n%s", str(e), traceback.format_exc())

    log.info("=" * 60)


if __name__ == "__main__":
    main()
