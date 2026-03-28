"""
data_extractor.py
=================
Structured extraction from PDF / DOCX documents.

- Loads PDF/DOCX files and converts them into Block lists via PdfLoader/DocxLoader.
- Extracts structured data (document info, headings, tables, images, references).
- Saves one *_extracted.json per document in the output folder.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.logger import log
from loaders.docxloader import DocxLoader
from loaders.pdfloader import PdfLoader

# ✅ FIX 1: Remove the unused import of REFERENCE_PATTERNS.
# Only extract_references_from_text is actually called in this file.
# The dead import would raise ImportError if the symbol is ever renamed.
from extractors.reference_extraction import extract_references_from_text

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


# ══════════════════════════════════════════════════════════════════════════════
#  BLOCK LOADER
# ══════════════════════════════════════════════════════════════════════════════


def load_document(file_path: Path) -> list:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PdfLoader().load(str(file_path))
    elif suffix == ".docx":
        return DocxLoader().load(str(file_path))
    raise ValueError(f"Unsupported file type: {suffix}")


# ✅ FIX 2: Removed dead function `_full_text()`.
# It was defined but never called anywhere in this file or in the codebase.
# Keeping dead helpers creates noise and false impressions of API surface.


# ══════════════════════════════════════════════════════════════════════════════
#  TOC / DOT-LEADER UTILITIES
# ══════════════════════════════════════════════════════════════════════════════


_TOC_DOT_RE = re.compile(r"\.{3,}")


def _is_toc_line(text: str) -> bool:
    """True if the line contains dot-leaders (TOC entry)."""
    return bool(_TOC_DOT_RE.search(text))


def _strip_toc_dots(text: str) -> str:
    """
    Remove dot-leader sequences and trailing page numbers.

    '3. RESPONSIBILITIES .............. 3'  ->  '3. RESPONSIBILITIES'
    'Table 1: Solvent quantities ........ 5' ->  'Table 1: Solvent quantities'
    """
    cleaned = re.sub(r"\s*\.{3,}\s*\d*\s*$", "", text).strip()
    cleaned = re.sub(r"\.{3,}", "", cleaned).strip()
    return cleaned


# ══════════════════════════════════════════════════════════════════════════════
#  HEADING HELPERS
# ══════════════════════════════════════════════════════════════════════════════


_HEADING_RE = re.compile(r"^(\d{1,2})(\.\d{1,2}){0,2}\.?\s+[A-Z]")


def _heading_level(text: str) -> int | None:
    """Return heading depth (1/2/3) or None if not a heading."""
    if _is_toc_line(text):
        return None
    m = _HEADING_RE.match(text.strip())
    if not m:
        return None
    numeric = text.strip().split()[0].rstrip(".")
    depth = numeric.count(".") + 1
    return min(depth, 3)


# ══════════════════════════════════════════════════════════════════════════════
#  EXTRACTOR: document info
# ══════════════════════════════════════════════════════════════════════════════


def extract_document_info(blocks: list) -> dict[str, Any]:
    LABELS = {
        "document_name":   ["Document Name", "Title", "Document Title"],
        "document_number": ["Document Number", "Doc No", "Document No", "SOP Number"],
        "version":         ["Version Number", "Version", "Rev", "Revision"],
        "department":      ["Department", "Dept"],
        "site":            ["Site", "Site/Division", "Division", "Location"],
        "organization":    ["Organization", "Sub Organization", "Company"],
        "date":            ["Date", "Effective Date", "Issue Date"],
        "prepared_by":     ["Prepared By", "Author"],
        "approved_by":     ["Approved By", "Reviewed By"],
    }

    result: dict[str, Any] = {k: None for k in LABELS}
    search_blocks = blocks[:40]
    full_text = "\n".join(b.text for b in search_blocks)

    for field_name, labels in LABELS.items():
        for label in labels:
            m = re.search(
                rf"(?i){re.escape(label)}\s*[:\-]\s*(.+?)(?:\n|$)",
                full_text,
            )
            if m:
                result[field_name] = m.group(1).strip()
                break
        if result[field_name]:
            continue
        # label block -> next block is value
        for i, blk in enumerate(search_blocks):
            norm = blk.text.rstrip(":").strip().lower()
            if any(norm == lbl.lower() for lbl in labels):
                if i + 1 < len(search_blocks):
                    candidate = search_blocks[i + 1].text.strip()
                    if candidate and len(candidate) < 200:
                        result[field_name] = candidate
                        break

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  EXTRACTOR: headers + content tree
# ══════════════════════════════════════════════════════════════════════════════


def extract_headers_and_content(blocks: list) -> list[dict]:
    """
    Build the full header tree with seq, section text, page, content,
    and sub_headers. TOC lines are skipped; dot-leaders are stripped.
    """

    # -- pass 1: collect heading blocks ---------------------------------------
    flat: list[dict] = []
    for blk in blocks:
        if _is_toc_line(blk.text):
            continue
        lvl = _heading_level(blk.text)
        if lvl is None:
            continue
        flat.append({
            "level":       lvl,
            "text":        _strip_toc_dots(blk.text),
            "page":        blk.page,
            # ✅ FIX 3: Use list index instead of id(blk) to identify blocks.
            # id() returns the memory address, which CPython can reuse for a
            # new object if an old one is garbage-collected between pass 1 and
            # pass 2. Using the enumeration index is stable and deterministic.
            "_blk_idx":    len(flat),   # index into flat (set after append)
            "content":     "",
            "sub_headers": [],
        })
        # Correct the stored index now that the append has happened.
        flat[-1]["_blk_idx"] = len(flat) - 1

    # Build a mapping from block list position → flat heading index.
    # We store the position in the original blocks list alongside each heading.
    # Re-do pass 1 with positional index tracking.
    flat = []
    block_pos_to_flat: dict[int, int] = {}
    for pos, blk in enumerate(blocks):
        if _is_toc_line(blk.text):
            continue
        lvl = _heading_level(blk.text)
        if lvl is None:
            continue
        flat_idx = len(flat)
        flat.append({
            "level":       lvl,
            "text":        _strip_toc_dots(blk.text),
            "page":        blk.page,
            "content":     "",
            "sub_headers": [],
        })
        block_pos_to_flat[pos] = flat_idx

    # -- pass 2: attach content blocks to their heading -----------------------
    cur_h_idx: int | None = None

    for pos, blk in enumerate(blocks):
        if _is_toc_line(blk.text):
            continue
        if _heading_level(blk.text) is not None:
            cur_h_idx = block_pos_to_flat.get(pos)
            continue
        if cur_h_idx is None:
            continue
        existing = flat[cur_h_idx]["content"]
        flat[cur_h_idx]["content"] = (
            (existing + "\n" + blk.text).strip() if existing else blk.text.strip()
        )

    # -- pass 3: deduplicate by numeric prefix, merge content -----------------
    seen:    dict[str, dict] = {}
    deduped: list[dict]      = []

    for h in flat:
        m   = re.match(r"^([\d\.]+)", h["text"])
        key = m.group(1).rstrip(".") if m else h["text"]
        if key not in seen:
            seen[key] = h
            deduped.append(h)
        else:
            if h["content"] and not seen[key]["content"]:
                seen[key]["content"] = h["content"]
            elif h["content"] and seen[key]["content"]:
                seen[key]["content"] = seen[key]["content"] + "\n" + h["content"]

    # -- pass 4: assign seq numbers + build nested tree -----------------------
    counters = [0, 0, 0]
    root:  list[dict] = []
    stack: list[dict] = []

    for h in deduped:
        lvl = h["level"]
        counters[lvl - 1] += 1
        for i in range(lvl, 3):
            counters[i] = 0

        seq = ".".join(str(counters[i]) for i in range(lvl) if counters[i] > 0)

        node: dict[str, Any] = {
            "seq":         seq,
            "section":     h["text"],
            "page":        h["page"],
            "content":     h["content"] or None,
            "sub_headers": [],
        }

        while stack and stack[-1]["level"] >= lvl:
            stack.pop()

        if stack:
            stack[-1]["node"]["sub_headers"].append(node)
        else:
            root.append(node)

        stack.append({"level": lvl, "node": node})

    return root


# ══════════════════════════════════════════════════════════════════════════════
#  EXTRACTOR: tables
# ══════════════════════════════════════════════════════════════════════════════


_TABLE_CAPTION_PAT = re.compile(r"^Table\s+\d+[\s:–\-]", re.IGNORECASE)


def extract_tables(blocks: list) -> list[dict]:
    tables: list[dict] = []
    seq = 0
    i   = 0

    while i < len(blocks):
        blk = blocks[i]

        # ✅ FIX 4: `blk.tables` raises AttributeError because the Block
        # dataclass has no `tables` field. Use getattr() with a None default
        # to safely handle both the current Block model (no tables field) and
        # any future enriched Block that carries extracted table data.
        blk_tables = getattr(blk, "tables", None)

        if blk_tables:
            caption = None
            for j in range(i - 1, max(i - 5, -1), -1):
                candidate_text = blocks[j].text
                if _is_toc_line(candidate_text):
                    continue
                if _TABLE_CAPTION_PAT.match(candidate_text):
                    caption = _strip_toc_dots(candidate_text)
                    break

            # ✅ FIX 5: Increment seq INSIDE the loop over blk_tables so
            # that each individual table gets its own unique sequence number.
            # The original incremented seq once before the loop, causing all
            # tables extracted from the same block to share the same seq value.
            for tbl_data in blk_tables:
                seq += 1
                tables.append({
                    "seq":     seq,
                    "caption": caption,
                    "page":    blk.page,
                    "data":    tbl_data,
                })
            i += 1
            continue

        if _is_toc_line(blk.text):
            i += 1
            continue

        # PDF: caption line -> collect following rows
        if _TABLE_CAPTION_PAT.match(blk.text):
            caption = _strip_toc_dots(blk.text)
            page    = blk.page
            rows: list[list[str]] = []
            j = i + 1
            while j < len(blocks):
                nb = blocks[j]
                if _is_toc_line(nb.text):
                    j += 1
                    continue
                if _heading_level(nb.text) is not None:
                    break
                if _TABLE_CAPTION_PAT.match(nb.text):
                    break
                row_text = nb.text.strip()
                if row_text:
                    cells = re.split(r"\s{2,}", row_text)
                    rows.append(cells)
                j += 1
            if rows:
                seq += 1
                tables.append({
                    "seq":     seq,
                    "caption": caption,
                    "page":    page,
                    "data":    rows,
                })
            i = j
            continue

        i += 1

    return tables


# ══════════════════════════════════════════════════════════════════════════════
#  EXTRACTOR: images
# ══════════════════════════════════════════════════════════════════════════════


_IMG_CAPTION_PAT = re.compile(
    r"^(Figure|Fig\.?|Image|Diagram|Chart|Graph|Illustration)\s*\d*[\s:–\-]",
    re.IGNORECASE,
)


def extract_images(blocks: list) -> list[dict]:
    images: list[dict] = []
    seq = 0

    for i, blk in enumerate(blocks):
        # ✅ FIX 6: Same as Fix 4 — `blk.images` raises AttributeError.
        blk_images = getattr(blk, "images", None)

        if blk_images:
            for img in blk_images:
                seq += 1
                caption = None
                for j in range(i + 1, min(i + 4, len(blocks))):
                    if _IMG_CAPTION_PAT.match(blocks[j].text):
                        caption = _strip_toc_dots(blocks[j].text)
                        break
                images.append({
                    "seq":     seq,
                    "caption": caption,
                    "page":    blk.page,
                    "data":    f"<image data, len={len(img) if isinstance(img, (bytes, bytearray)) else 'object'}>",
                })
            continue

        if _IMG_CAPTION_PAT.match(blk.text):
            seq += 1
            images.append({
                "seq":     seq,
                "caption": _strip_toc_dots(blk.text),
                "page":    blk.page,
                "data":    None,
            })

    return images


# ══════════════════════════════════════════════════════════════════════════════
#  EXTRACTOR: references  (uses reference_extraction.py engine)
# ══════════════════════════════════════════════════════════════════════════════


REFERENCE_SECTION_PATTERNS = [
    r"^list\s+of\s+forms?$",
    r"^references?\s*[/\\]?\s*guidelines?(\s*\(hyperlinks?\))?$",
    r"^internal\s+references?$",
    r"^external\s+references?$",
    r"^related\s+documents?$",
    r"^associated\s+documents?$",
    r"^change\s+history$",
]


def _is_reference_section_heading(line: str) -> bool:
    for pat in REFERENCE_SECTION_PATTERNS:
        if re.match(pat, line.strip(), re.IGNORECASE):
            return True
    return False


def extract_references(blocks: list) -> list[dict]:
    """
    Extract references using the engine from reference_extraction.py.
    Explicit refs (inside reference sections) are preferred; inline refs
    are included as fallback.

    Returns a flat list ordered: explicit first, then inline-only.
    Each entry includes an 'explicit' flag so callers know the source.
    """
    inline_refs:   dict[str, dict] = {}
    explicit_refs: dict[str, dict] = {}
    in_ref_section = False

    for blk in blocks:
        line = blk.text.strip()
        if not line or _is_toc_line(line):
            continue

        heading_text = re.sub(r"^[\d\.]+\s*", "", line)
        if _is_reference_section_heading(heading_text):
            in_ref_section = True
            continue

        if re.match(r"^\d+\.\s+[A-Z]", line) and in_ref_section:
            in_ref_section = False

        for ref in extract_references_from_text(line):
            ref_id = ref["ref_id"]
            if in_ref_section:
                explicit_refs[ref_id] = ref
            else:
                inline_refs.setdefault(ref_id, ref)

    # Explicit overrides inline for the same ref_id.
    merged = {**inline_refs, **explicit_refs}

    result: list[dict] = []
    for seq, (ref_id, ref) in enumerate(merged.items(), start=1):
        result.append({
            "seq":      seq,
            "ref_id":   ref["ref_id"],
            "ref_type": ref["ref_type"],
            "raw_text": ref["raw_text"],
            "explicit": ref_id in explicit_refs,
        })

    return result


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE
# ══════════════════════════════════════════════════════════════════════════════


def process_document(file_path: Path) -> dict[str, Any]:
    log.info("Loading: %s", file_path.name)
    blocks = load_document(file_path)
    log.info("  -> %d blocks, %d pages",
             len(blocks), max((b.page for b in blocks), default=0))

    doc_info   = extract_document_info(blocks)
    headers    = extract_headers_and_content(blocks)
    tables     = extract_tables(blocks)
    images     = extract_images(blocks)
    references = extract_references(blocks)

    log.info("  -> headers=%d  tables=%d  images=%d  references=%d",
             len(headers), len(tables), len(images), len(references))

    return {
        "source":        str(file_path),
        "document_info": doc_info,
        "headers":       headers,
        "tables":        tables,
        "images":        images,
        "references":    references,
    }


def _serialise(obj: Any) -> Any:
    if isinstance(obj, dict):           return {k: _serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):  return [_serialise(i) for i in obj]
    if isinstance(obj, bytes):          return f"<bytes len={len(obj)}>"
    return obj


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESSOR CLASS
# ══════════════════════════════════════════════════════════════════════════════


class DocumentExtractionProcessor:

    def __init__(self, input_dir: Path, output_dir: Path, max_workers: int = 4) -> None:
        self.input_dir   = input_dir
        self.output_dir  = output_dir
        self.max_workers = max_workers
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _collect(self) -> list[Path]:
        # ✅ FIX 7: Use rglob("*") instead of iterdir() so documents in
        # subdirectories are discovered. iterdir() is a flat, single-level
        # scan — any document nested one level deeper is silently ignored.
        # rglob is consistent with how collect_chunks() uses os.walk().
        files = sorted(
            f for f in self.input_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            log.warning("No supported files found in '%s'.", self.input_dir)
        return files

    def _save(self, data: dict, file_path: Path) -> Path:
        out = self.output_dir / f"{file_path.stem}_extracted.json"
        out.write_text(
            json.dumps(_serialise(data), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        log.info("Saved -> %s", out)
        return out

    def run(self) -> list[Path]:
        files = self._collect()
        log.info("Found %d document(s) in '%s'", len(files), self.input_dir)

        # ✅ FIX 8: Collect results into a dict keyed by path, then reassemble
        # in the original sorted order. as_completed() returns futures in
        # non-deterministic completion order, making the `saved` list ordering
        # vary between runs — same pattern already fixed in collect_chunks().
        results: dict[Path, Optional[Path]] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_map = {pool.submit(process_document, fp): fp for fp in files}
            for future in as_completed(future_map):
                fp = future_map[future]
                try:
                    results[fp] = self._save(future.result(), fp)
                except Exception as exc:
                    log.error("[%s] Failed: %s", fp.name, exc)
                    results[fp] = None

        saved = [results[fp] for fp in files if results.get(fp) is not None]
        log.info("Done. %d/%d document(s) extracted.", len(saved), len(files))
        return saved


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract structured data from PDF/DOCX documents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_extractor.py
  python data_extractor.py --input docs/ --output results/
  python data_extractor.py --input docs/ --output results/ --workers 8
        """,
    )
    parser.add_argument("--input",   "-i", default="documents/", help="Input folder  (default: documents/)")
    parser.add_argument("--output",  "-o", default="output/",    help="Output folder (default: output/)")
    parser.add_argument("--workers", "-w", default=4, type=int,  help="Parallel workers (default: 4)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    if not input_dir.exists():
        log.error("Input directory '%s' does not exist.", input_dir)
        raise SystemExit(1)

    DocumentExtractionProcessor(
        input_dir   = input_dir,
        output_dir  = Path(args.output),
        max_workers = args.workers,
    ).run()


if __name__ == "__main__":
    main()
