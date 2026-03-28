"""
reference_extraction.py
========================
Reference extractor + Neo4j graph pusher.

Config is read via core/config.py (env > .env > defaults).
Uses: logger.py, docxloader.py, pdfloader.py,
      section_slicer.py, metadata_extractor.py

Usage:
    python reference_extraction.py                        # all docs in input_dir
    python reference_extraction.py path/to/document.pdf   # single file
"""

from __future__ import annotations

import sys
import json
import re
from pathlib import Path

from core.logger import log
from loaders.docxloader import DocxLoader
from loaders.pdfloader import PdfLoader
from extractors.metadata_extractor import DocumentExtractor

# ✅ FIX 1: Do NOT call get_settings() at module level.
# The original ran SETTINGS = get_settings() on every import, which means
# importing REFERENCE_PATTERNS or extract_references_from_text (done by
# data_extractor.py) triggered a full .env parse and filesystem scan as a
# side effect. This breaks test isolation and surprises every downstream
# importer. Config is now fetched lazily inside the functions that need it.
from core.config import get_settings


# ─────────────────────────────────────────────────────────────────────────────
# REFERENCE PATTERNS  (pure constants — safe at module level)
# ─────────────────────────────────────────────────────────────────────────────

REFERENCE_PATTERNS = [
    (r"\bSOP[-\s][A-Z0-9][-A-Z0-9]*\d[-A-Z0-9]*",  "SOP"),
    (r"\bMFT[-\s]?\d+",                              "FORM"),
    (r"\bML[-\s]?\d+",                               "LABEL"),
    (r"\bDCC[-\s]?\d+",                              "DCC"),
    (r"\b[A-Z]{2,5}-\d{3,6}\b",                     "DOC_REF"),
    (r"\bdoi\s*:\s*10\.\d{4,}/\S+",                 "DOI"),
    (r"https?://[^\s\)\"\']+",                       "URL"),
    (r"\b(?:Annex|Appendix|Exhibit)\s+[A-Z0-9]+",   "ANNEX"),
]

REFERENCE_SECTION_PATTERNS = [
    r"^list\s+of\s+forms?$",
    r"^references?\s*[/\\]?\s*guidelines?(\s*\(hyperlinks?\))?$",
    r"^internal\s+references?$",
    r"^external\s+references?$",
    r"^related\s+documents?$",
    r"^associated\s+documents?$",
    r"^change\s+history$",
]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def is_reference_section_heading(line: str) -> bool:
    for pat in REFERENCE_SECTION_PATTERNS:
        if re.match(pat, line.strip(), re.IGNORECASE):
            return True
    return False


def normalize_ref(ref: str, ref_type: str = "") -> str:
    if ref_type in ("URL", "HYPERLINK"):
        return ref.strip()
    return re.sub(r"\s+", "-", ref.strip().upper())


def extract_references_from_text(text: str) -> list[dict]:
    found: dict[str, dict] = {}
    for pattern, ref_type in REFERENCE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            raw    = m.group(0).strip()
            ref_id = normalize_ref(raw, ref_type)
            if ref_id not in found:
                found[ref_id] = {
                    "ref_id":   ref_id,
                    "ref_type": ref_type,
                    "raw_text": raw,
                }
    return list(found.values())


# ─────────────────────────────────────────────────────────────────────────────
# HYPERLINK EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────


def extract_pdf_hyperlinks(path: Path) -> list[dict]:
    try:
        import fitz
    except ImportError:
        log.warning("PyMuPDF not installed — skipping PDF hyperlinks. Run: pip install pymupdf")
        return []
    links: list[dict] = []
    seen:  set[str]   = set()
    # ✅ FIX 2: Use `with fitz.open(...)` context manager so the PDF file
    # handle is closed on exception. The original called doc.close() after the
    # loop — if any page.get_links() raised, the file was never closed.
    with fitz.open(str(path)) as doc:
        for page in doc.pages():
            for link in page.get_links():
                uri = link.get("uri", "").strip()
                if uri and uri not in seen:
                    seen.add(uri)
                    links.append({"ref_id": uri, "ref_type": "HYPERLINK", "raw_text": uri})
    return links


def extract_docx_hyperlinks(path: Path) -> list[dict]:
    try:
        from docx import Document
    except ImportError:
        log.warning("python-docx not installed — skipping DOCX hyperlinks.")
        return []
    links: list[dict] = []
    seen:  set[str]   = set()
    doc = Document(str(path))
    for rel in doc.part.rels.values():
        if "hyperlink" in rel.reltype:
            # ✅ FIX 3: `rel._target` is a private attribute that can be
            # removed or renamed without notice in any python-docx release.
            # The correct public API is `rel.target_ref`.
            uri = (rel.target_ref or "").strip()
            if uri and uri not in seen:
                seen.add(uri)
                links.append({"ref_id": uri, "ref_type": "HYPERLINK", "raw_text": uri})
    return links


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────


def extract_references(document_path: Path) -> dict[str, list]:
    """
    Extract all references from a PDF or DOCX file.
    Returns a dict keyed by ref_type: { "SOP": [...], "URL": [...], ... }
    Explicit refs (inside a recognised reference section) override inline ones.
    Hyperlinks are merged last.
    """
    suffix         = document_path.suffix.lower()
    inline_refs:   dict[str, dict] = {}
    explicit_refs: dict[str, dict] = {}
    hyperlinks:    dict[str, dict] = {}
    in_ref_section = False

    # ── PDF ──────────────────────────────────────────────────────────────────
    if suffix == ".pdf":
        try:
            import pdfplumber
        except ImportError:
            log.error("pdfplumber not installed. Run: pip install pdfplumber")
            return {}

        for link in extract_pdf_hyperlinks(document_path):
            hyperlinks[link["ref_id"]] = link

        with pdfplumber.open(str(document_path)) as pdf:
            for page in pdf.pages:
                text  = page.extract_text() or ""
                lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
                for line in lines:
                    if re.match(r"^page\s+\d+\s+of\s+\d+$", line, re.IGNORECASE):
                        continue
                    if is_reference_section_heading(line):
                        in_ref_section = True
                        continue
                    if re.match(r"^\d+\.\s+\S", line) and in_ref_section:
                        in_ref_section = False
                    for r in extract_references_from_text(line):
                        if in_ref_section:
                            explicit_refs[r["ref_id"]] = r
                        else:
                            # ✅ FIX 4: Use setdefault so the FIRST occurrence
                            # of an inline ref is kept, not the last.
                            # Consistent with data_extractor.py's behaviour.
                            inline_refs.setdefault(r["ref_id"], r)

    # ── DOCX ─────────────────────────────────────────────────────────────────
    elif suffix == ".docx":
        from docx import Document
        from docx.text.paragraph import Paragraph

        for link in extract_docx_hyperlinks(document_path):
            hyperlinks[link["ref_id"]] = link

        doc = Document(str(document_path))
        for element in doc.element.body:
            tag = element.tag.split("}")[-1]
            if tag != "p":
                continue
            try:
                para = Paragraph(element, doc)
                line = para.text.strip()
                if not line:
                    continue
                if is_reference_section_heading(line):
                    in_ref_section = True
                    continue
                if re.match(r"^\d+\.\s+\S", line) and in_ref_section:
                    in_ref_section = False
                for r in extract_references_from_text(line):
                    if in_ref_section:
                        explicit_refs[r["ref_id"]] = r
                    else:
                        inline_refs.setdefault(r["ref_id"], r)  # ✅ FIX 4
            except Exception:
                continue

    else:
        log.warning("Unsupported file type: %s", document_path.suffix)
        return {}

    # Explicit overrides inline for same ref_id; hyperlinks merged last.
    all_refs = {**inline_refs, **explicit_refs, **hyperlinks}
    segregated: dict[str, list] = {}
    for ref in all_refs.values():
        segregated.setdefault(ref["ref_type"], []).append({
            "ref_id":   ref["ref_id"],
            "raw_text": ref["raw_text"],
        })

    return segregated


# ─────────────────────────────────────────────────────────────────────────────
# METADATA via DocumentExtractor
# ─────────────────────────────────────────────────────────────────────────────


def load_template() -> str:
    """
    Return the template_path string from settings.
    Returns "" if not configured or file not found.
    """
    # ✅ FIX 5: load_template() previously returned a loaded dict and used the
    # module-level TEMPLATE_PATH global (stale after CLI overrides). Now returns
    # the raw path string so callers can pass it directly to DocumentExtractor,
    # and reads from get_settings() lazily to honour any runtime overrides.
    tp = get_settings().template_path
    if not tp:
        return ""
    if not Path(tp).is_file():
        log.warning("Template not found at %s — metadata extraction skipped", tp)
        return ""
    return tp


def get_doc_metadata(document_path: Path, template_path: str) -> dict:
    """
    Use DocumentExtractor to pull metadata from the document.
    Returns flattened key_value fields from all key_value sections.
    """
    # ✅ FIX 6: `get_doc_metadata` previously called DocumentExtractor(template)
    # with a pre-loaded dict and extractor.extract(document_path) with a Path.
    # After the metadata_extractor.py fix, DocumentExtractor takes template_path
    # and extract() takes (blocks, context). Both mismatches caused TypeError.
    if not template_path:
        return {}
    try:
        blocks = (
            PdfLoader().load(str(document_path))
            if document_path.suffix.lower() == ".pdf"
            else DocxLoader().load(str(document_path))
        )
        extractor = DocumentExtractor(template_path)
        result    = extractor.extract(blocks, {"document_name": document_path.name})
        meta: dict = {}
        for sec_data in result.get("sections", {}).values():
            if isinstance(sec_data, dict):
                meta.update(sec_data)
        return meta
    except Exception as exc:
        log.warning("Metadata extraction failed for %s: %s", document_path.name, exc)
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# SAVE TO JSON
# ─────────────────────────────────────────────────────────────────────────────


def save_references(references: dict, doc_stem: str) -> Path:
    # ✅ FIX 1 (continued): Read OUTPUT_DIR lazily at call time.
    out_dir = Path(get_settings().output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{doc_stem}_references.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(references, f, indent=2, ensure_ascii=False)
    log.info("Saved references → %s", out_file)
    return out_file


# ─────────────────────────────────────────────────────────────────────────────
# NEO4J STORAGE
# ─────────────────────────────────────────────────────────────────────────────


def store_in_neo4j(doc_name: str, references: dict, doc_meta: dict) -> None:
    try:
        from neo4j import GraphDatabase
    except ImportError:
        log.error("neo4j package not installed. Run: pip install neo4j")
        return

    # ✅ FIX 1 (continued): Read Neo4j credentials lazily at call time.
    settings = get_settings()
    if not settings.neo4j_password:
        log.warning("neo4j_password not set — skipping Neo4j push")
        return

    source_title   = doc_meta.get("title",           doc_name)
    source_doc_num = doc_meta.get("document_number", "")

    # ✅ FIX 7: Wrap driver creation AND session in try/finally so the
    # driver is ALWAYS closed even if an exception fires mid-session.
    # The original placed driver.close() INSIDE the try block — any
    # exception during the session would skip it, leaking the connection.
    driver = None
    try:
        driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        with driver.session(database=settings.neo4j_database) as session:

            session.run(
                """
                MERGE (d:Document {doc_name: $doc_name})
                SET d.title      = $title,
                    d.doc_number = $doc_number
                """,
                doc_name   = doc_name,
                title      = source_title,
                doc_number = source_doc_num,
            )

            total = 0
            for ref_type, refs in references.items():
                for ref in refs:
                    ref_id   = ref["ref_id"]
                    raw_text = ref["raw_text"]
                    total   += 1

                    session.run(
                        """
                        MATCH (d:Document {doc_name: $doc_name})
                        MERGE (r:Reference {ref_id: $ref_id})
                        ON CREATE SET
                            r.ref_type               = $ref_type,
                            r.raw_text               = $raw_text,
                            r.source_title           = $source_title,
                            r.source_document_number = $source_doc_num
                        MERGE (d)-[:CITES]->(r)
                        """,
                        doc_name       = doc_name,
                        ref_id         = ref_id,
                        ref_type       = ref_type,
                        raw_text       = raw_text,
                        source_title   = source_title,
                        source_doc_num = source_doc_num,
                    )

                    session.run(
                        """
                        MATCH (src:Document {doc_name: $src_doc})
                        MATCH (tgt:Document)
                        WHERE (tgt.doc_name = $ref_id OR tgt.doc_number = $ref_id)
                          AND src.doc_name <> tgt.doc_name
                        MERGE (src)-[:REFERENCES {ref_type: $ref_type}]->(tgt)
                        """,
                        src_doc  = doc_name,
                        ref_id   = ref_id,
                        ref_type = ref_type,
                    )

            log.info("Neo4j ✓ %s → %d references stored", doc_name, total)
            for ref_type, refs in references.items():
                log.info("   %-12s : %d", ref_type, len(refs))

    except Exception as exc:
        log.error("Neo4j storage failed for %s: %s", doc_name, exc)
    finally:
        if driver is not None:
            driver.close()


# ─────────────────────────────────────────────────────────────────────────────
# PROCESS ONE DOCUMENT
# ─────────────────────────────────────────────────────────────────────────────


def process_document(document_path: Path, template_path: str) -> None:
    log.info("=" * 60)
    log.info("Processing: %s", document_path.name)

    references = extract_references(document_path)
    # ✅ FIX 6 (continued): Pass template_path string, not a loaded dict.
    doc_meta   = get_doc_metadata(document_path, template_path)

    total = sum(len(v) for v in references.values())
    log.info("Title          : %s", doc_meta.get("title",           "Not found"))
    log.info("Document Number: %s", doc_meta.get("document_number", "Not found"))
    log.info("Total references found: %d", total)
    for ref_type, refs in references.items():
        log.info("   %-12s : %d", ref_type, len(refs))
        for r in refs:
            log.info("               %s", r["raw_text"])

    save_references(references, document_path.stem)
    store_in_neo4j(document_path.stem, references, doc_meta)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────


def main() -> int:
    # ✅ FIX 5 (continued): load_template() now returns a path string.
    template_path = load_template()

    if len(sys.argv) >= 2:
        doc_path = Path(sys.argv[1])
        if not doc_path.exists():
            log.error("File not found: %s", doc_path)
            return 1
        process_document(doc_path, template_path)
        return 0

    # ✅ FIX 1 (continued): Read INPUT_DIR lazily at main() call time.
    input_dir = Path(get_settings().input_dir)
    if not input_dir.is_dir():
        log.error("input_dir not found: %s", input_dir)
        return 1

    docs = sorted(
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in (".pdf", ".docx")
    )

    if not docs:
        log.warning("No .pdf or .docx files found in: %s", input_dir)
        return 0

    log.info("Found %d document(s) to process", len(docs))

    for doc_path in docs:
        try:
            process_document(doc_path, template_path)
        except Exception as exc:
            log.error("Failed: %s — %s", doc_path.name, exc)

    log.info("=" * 60)
    log.info("Done. Open Neo4j Browser: http://localhost:7474")
    return 0


if __name__ == "__main__":
    sys.exit(main())
