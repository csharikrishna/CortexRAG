from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Any

from core.config import get_settings
from core.logger import log
from databases.graphdb import Neo4jGraph
from extractors.metadata_extractor import DocumentExtractor
from indexing.chunking import load_template
from loaders.docxloader import DocxLoader
from loaders.pdfloader import PdfLoader


def parse_args() -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--template", default=None)
    parser.add_argument("--skip_neo4j", action="store_true")

    args, _ = parser.parse_known_args()
    overrides = {k: v for k, v in vars(args).items() if v is not None}

    if "template" in overrides:
        overrides["template_path"] = overrides.pop("template")

    return overrides


def run_metadata_pipeline(overrides: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract structural metadata and return it keyed by document name."""
    settings = get_settings(overrides)
    log.info("Starting Metadata Extraction Pipeline ...")

    if not settings.template_path:
        log.warning("No template provided. Skipping Metadata Extraction Pipeline.")
        return {}

    template = load_template(settings.template_path)
    if not template:
        log.error("Failed to load template.")
        return {}

    extractor = DocumentExtractor(template_path=settings.template_path)
    input_dir = Path(settings.input_dir)

    if not input_dir.is_dir():
        log.error("Input directory %s not found.", settings.input_dir)
        return {}

    doc_file = os.environ.get("DOC_FILE")
    if doc_file:
        doc_paths = [input_dir / doc_file]
        doc_paths = [path for path in doc_paths if path.exists()]
    else:
        pdf_files = list(input_dir.glob("**/*.pdf"))
        docx_files = list(input_dir.glob("**/*.docx"))
        doc_paths = sorted(pdf_files + docx_files)

    if not doc_paths:
        log.warning("No files found.")
        return {}

    out_dir = Path(settings.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    for index, path in enumerate(doc_paths, 1):
        log.info("Extracting metadata [%d/%d]: %s", index, len(doc_paths), path.name)
        try:
            if path.suffix.lower() == ".pdf":
                blocks = PdfLoader().load(str(path))
            else:
                blocks = DocxLoader().load(str(path))

            doc_data = extractor.extract(blocks, {"document_name": path.name})
            doc_data.setdefault("document_info", {})
            doc_data["document_info"]["document_name"] = path.name

            out_file = out_dir / f"{path.stem}_meta.json"
            with out_file.open("w", encoding="utf-8") as handle:
                json.dump(doc_data, handle, indent=2)

            results[path.name] = doc_data
        except Exception as exc:
            log.error("Failed: %s: %s\n%s", path.name, str(exc), traceback.format_exc())

    if not settings.skip_neo4j and results:
        try:
            with Neo4jGraph(
                uri=settings.neo4j_uri,
                user=settings.neo4j_user,
                password=settings.neo4j_password,
                database=settings.neo4j_database,
            ) as graph:
                for doc_data in results.values():
                    try:
                        graph.push_document(doc_data)
                    except Exception as exc:
                        log.error("Neo4j push failed: %s", str(exc))
        except Exception as exc:
            log.error("Neo4j connection failed: %s", str(exc))

    return results


def main() -> None:
    overrides = parse_args()
    run_metadata_pipeline(overrides)


if __name__ == "__main__":
    main()
