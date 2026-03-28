"""
chunking.py
===========
Section-aware document chunking with context preservation.

PREVIOUS CHUNKING METHOD
-------------------------
The original approach in build_index_and_similarity_report.py used:
1. Pure word-count accumulation: sentences were concatenated until reaching
   a 150-word limit, then flushed as a chunk.
2. No overlap: consecutive chunks shared zero context. A concept split across
   the boundary was lost to both chunks.
3. No context metadata: chunks carried only doc_name, page, and section_name.
   Readers of a chunk had no idea WHERE in the document hierarchy it came from.
4. Paragraph boundaries were respected (double-newline splits) but within a
   paragraph, the chunker simply packed sentences by word count.

IMPROVED CHUNKING METHOD
--------------------------
This module implements section-wise chunking with context preservation:

1. **Section Boundary Respect**: Each section is chunked independently.
   A chunk never crosses a section boundary, preserving coherent topical units.

2. **Sentence-Level Overlap**: Consecutive chunks share `overlap_sentences`
   (default: 2) trailing sentences from the previous chunk.

3. **Context Metadata**: Every chunk carries a `section_path` string
   (e.g., "PROCEDURE > Cleaning Steps > Step 3") giving the full heading
   hierarchy.

4. **Improved Sentence Splitting**: Abbreviations (e.g., "i.e.", "Dr.")
   are protected from false sentence splits.

5. **Configurable Parameters**:
   - chunk_size: max words per chunk (default 150)
   - overlap_sentences: number of sentences to repeat (default 2)
   - min_content_words: minimum words for a chunk to be kept (default 10)
"""

from __future__ import annotations

import os
import re
import uuid
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from core.logger import log
from loaders.docxloader import DocxLoader
from loaders.pdfloader import PdfLoader
from extractors.section_slicer import SectionSlicer
from utils.postprocessing import PostProcessor
from utils.text_utils import (
    is_body_section_name,
    is_skip_heading,
    is_body_line,
    split_into_sentences,
    split_into_paragraphs,
    normalize_text_for_embedding,
    auto_detect_sections,
)


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASS
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Chunk:
    """A single chunk of document text with metadata."""
    id: str
    doc_name: str
    page: int
    section_name: str
    text: str
    section_path: str = ""
    embedding: Optional[np.ndarray] = None
    cluster_id: Optional[int] = None
    match_pct: Optional[float] = None
    is_duplicate: bool = False
    raw_text: str = ""
    rewritten_text: str = ""
    normalized_text: str = ""
    category: str = ""
    category_confidence: float = 0.0
    category_keywords: list[str] = field(default_factory=list)
    category_summary: str = ""

    def __post_init__(self) -> None:
        if not self.raw_text:
            self.raw_text = self.text


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _emit_long_sentence(
    sent: str,
    chunk_size: int,
    min_words: int,
    chunks: list[str],
) -> None:
    """
    ✅ FIX 1: Handle sentences longer than chunk_size by splitting them into
    multiple word-boundary sub-chunks.

    The original code did `words[:chunk_size]` and discarded everything after
    the first chunk_size words — silently losing the tail of any long sentence.
    """
    words = sent.split()
    for w_start in range(0, len(words), chunk_size):
        sub = " ".join(words[w_start : w_start + chunk_size])
        if len(sub.split()) >= min_words:
            chunks.append(sub)


def _font_matches(block: Any, font_cfg: dict[str, Any]) -> bool:
    """Return True when a block satisfies configured font constraints."""
    if not font_cfg:
        return True

    size_min = font_cfg.get("size_min")
    size_max = font_cfg.get("size_max")
    req_bold = font_cfg.get("bold")

    if size_min and block.font_size > 0 and block.font_size < size_min:
        return False
    if size_max and block.font_size > 0 and block.font_size > size_max:
        return False
    if req_bold is not None and block.bold != req_bold:
        return False
    return True


def _build_heading_matchers(section_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Compile heading-tree rules into matchers reusable by the chunker."""
    heading_tree = section_cfg.get("output", {}).get("heading_tree", {})
    levels_cfg = heading_tree.get("levels", [])
    matchers: list[dict[str, Any]] = []

    for level_cfg in sorted(levels_cfg, key=lambda item: item.get("level", 99)):
        detection = level_cfg.get("detection", {})
        pattern_text = detection.get("text_pattern", "")
        try:
            pattern = re.compile(pattern_text, re.IGNORECASE) if pattern_text else None
        except re.error:
            pattern = None

        matchers.append(
            {
                "level": level_cfg.get("level"),
                "styles": [style.lower() for style in detection.get("styles", [])],
                "font": detection.get("font", {}),
                "alignment": detection.get("alignment", ""),
                "pattern": pattern,
            }
        )

    return matchers


def _classify_heading_level(block: Any, matchers: list[dict[str, Any]]) -> int | None:
    """Return the configured heading level for a block, if it matches one."""
    for matcher in matchers:
        if matcher["styles"] and block.style.lower() not in matcher["styles"]:
            continue
        if not _font_matches(block, matcher["font"]):
            continue
        if matcher["alignment"] and block.alignment != matcher["alignment"]:
            continue
        if matcher["pattern"] and not matcher["pattern"].match(block.text.strip()):
            continue
        return matcher["level"]
    return None


def _split_blocks_by_heading_rules(
    sec_name: str,
    sec_cfg: dict[str, Any],
    sec_blocks: list[Any],
) -> list[tuple[str, list[Any]]]:
    """
    Split a template section into heading-aware segments using the same
    rule-based heading definitions as metadata extraction.
    """
    matchers = _build_heading_matchers(sec_cfg)
    if not matchers or not sec_blocks:
        return []

    segments: list[tuple[str, list[Any]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_blocks: list[Any] = []

    def current_path() -> str:
        labels = [label for _, label in heading_stack if label]
        return " > ".join(labels) if labels else sec_name

    def flush_segment() -> None:
        nonlocal current_blocks
        if not current_blocks:
            return
        segments.append((current_path(), current_blocks))
        current_blocks = []

    for block in sec_blocks:
        level = _classify_heading_level(block, matchers)
        if level is not None:
            flush_segment()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, block.text.strip()))
            continue
        current_blocks.append(block)

    flush_segment()
    return segments


def _append_chunks_from_blocks(
    chunks: list[Chunk],
    doc_name: str,
    section_name: str,
    section_path: str,
    sec_blocks: list[Any],
    chunk_size: int,
    min_content_words: int,
    overlap_sentences: int,
    post_procs: list[dict[str, Any]] | None = None,
) -> None:
    """Convert a block slice into chunk objects and append them to the output."""
    if not sec_blocks:
        return

    pp = PostProcessor()
    raw_lines = [pp.run(block.text, post_procs or []) for block in sec_blocks]
    body_lines = [line for line in raw_lines if is_body_line(line)]
    section_text = "\n".join(body_lines).strip()
    if not section_text:
        return

    first_page = sec_blocks[0].page
    for raw in chunk_section_text(
        section_text,
        chunk_size=chunk_size,
        min_words=min_content_words,
        overlap_sentences=overlap_sentences,
    ):
        if normalize_text_for_embedding(raw):
            chunks.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    doc_name=doc_name,
                    page=first_page,
                    section_name=section_name,
                    section_path=section_path,
                    text=raw,
                )
            )


def chunk_document_blocks(
    blocks: list[Any],
    doc_name: str,
    chunk_size: int = 150,
    min_content_words: int = 10,
    overlap_sentences: int = 2,
    template: dict | None = None,
) -> list[Chunk]:
    """Chunk a single already-loaded document into section-aware chunks."""
    chunks: list[Chunk] = []

    if not blocks:
        log.warning("No blocks extracted from %s", doc_name)
        return chunks

    if template:
        try:
            slicer = SectionSlicer(template)
            slices = slicer.slice(blocks)

            for sec_cfg, sec_blocks in slices:
                if not sec_blocks:
                    continue

                sec_name = sec_cfg.get("name", "unknown")
                if not is_body_section_name(sec_name):
                    log.info("    Skipping section: %s", sec_name)
                    continue

                post_procs = sec_cfg.get("output", {}).get("post_processors", [])
                heading_segments = _split_blocks_by_heading_rules(sec_name, sec_cfg, sec_blocks)

                if heading_segments:
                    for section_path, section_blocks in heading_segments:
                        leaf_section = section_path.split(" > ")[-1].strip() or sec_name
                        _append_chunks_from_blocks(
                            chunks=chunks,
                            doc_name=doc_name,
                            section_name=leaf_section,
                            section_path=section_path,
                            sec_blocks=section_blocks,
                            chunk_size=chunk_size,
                            min_content_words=min_content_words,
                            overlap_sentences=overlap_sentences,
                            post_procs=post_procs,
                        )
                    continue

                _append_chunks_from_blocks(
                    chunks=chunks,
                    doc_name=doc_name,
                    section_name=sec_name,
                    section_path=sec_name,
                    sec_blocks=sec_blocks,
                    chunk_size=chunk_size,
                    min_content_words=min_content_words,
                    overlap_sentences=overlap_sentences,
                    post_procs=post_procs,
                )

            if chunks:
                log.info("    -> %d chunks (template) from %s", len(chunks), doc_name)
                return chunks

            log.info(
                "    Template produced 0 chunks for %s - falling back to auto-detection.",
                doc_name,
            )
        except Exception as exc:
            log.warning(
                "    Template slicing failed for %s: %s - falling back to auto-detection.",
                doc_name,
                exc,
            )

    sections = auto_detect_sections(blocks)
    log.info("    Auto-detected %d section(s) in %s", len(sections), doc_name)

    for sec_name, _, sec_blocks in sections:
        if is_skip_heading(sec_name):
            log.info("    Skipping section: %s", sec_name)
            continue
        _append_chunks_from_blocks(
            chunks=chunks,
            doc_name=doc_name,
            section_name=sec_name,
            section_path=sec_name,
            sec_blocks=sec_blocks,
            chunk_size=chunk_size,
            min_content_words=min_content_words,
            overlap_sentences=overlap_sentences,
        )

    log.info("    -> %d chunks (auto sections) from %s", len(chunks), doc_name)
    return chunks


def chunk_document_file(
    fpath: str,
    input_dir: str,
    chunk_size: int,
    min_content_words: int,
    overlap_sentences: int,
    template: dict | None = None,
) -> list[Chunk]:
    """Load and chunk a single document file."""
    doc_name = os.path.relpath(fpath, input_dir)

    try:
        blocks = (
            PdfLoader().load(fpath)
            if fpath.lower().endswith(".pdf")
            else DocxLoader().load(fpath)
        )
    except Exception as exc:
        log.error("Failed to load %s: %s", doc_name, exc)
        return []

    return chunk_document_blocks(
        blocks=blocks,
        doc_name=doc_name,
        chunk_size=chunk_size,
        min_content_words=min_content_words,
        overlap_sentences=overlap_sentences,
        template=template,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SECTION-AWARE CHUNKING
# ─────────────────────────────────────────────────────────────────────────────


def chunk_section_text(
    text: str,
    chunk_size: int = 150,
    min_words: int = 10,
    overlap_sentences: int = 2,
) -> List[str]:
    """
    Split section text into overlapping chunks that respect sentence and
    paragraph boundaries.

    Parameters
    ----------
    text : str
        The section text to chunk.
    chunk_size : int
        Maximum number of words per chunk.
    min_words : int
        Minimum words required for a chunk to be kept.
    overlap_sentences : int
        Number of sentences from the end of the previous chunk to carry
        over into the next chunk for context continuity.

    Returns
    -------
    List of chunk strings.
    """
    paragraphs = split_into_paragraphs(text)
    all_sentences: List[str] = []
    for para in paragraphs:
        sents = split_into_sentences(para)
        all_sentences.extend(sents)

    if not all_sentences:
        return []

    chunks: List[str] = []
    start_idx = 0

    while start_idx < len(all_sentences):
        current_sents: List[str] = []
        current_words = 0

        idx = start_idx
        while idx < len(all_sentences):
            sent = all_sentences[idx]
            sent_words = len(sent.split())

            if sent_words == 0:
                idx += 1
                continue

            # ✅ FIX 1 applied: oversized sentence → emit multiple sub-chunks,
            # then advance past it. The original discarded everything after
            # the first chunk_size words.
            if sent_words > chunk_size and not current_sents:
                _emit_long_sentence(sent, chunk_size, min_words, chunks)
                idx += 1
                start_idx = idx
                break

            # Would adding this sentence exceed the limit?
            if current_sents and current_words + sent_words > chunk_size:
                break

            current_sents.append(sent)
            current_words += sent_words
            idx += 1

        if current_sents:
            candidate = " ".join(current_sents)
            if len(candidate.split()) >= min_words:
                chunks.append(candidate)

            sents_consumed = len(current_sents)
            if idx >= len(all_sentences):
                break

            # Step back by overlap_sentences for the next chunk.
            # ✅ FIX 2: Guard overlap so we always advance by at least 1,
            # preventing an infinite loop when sents_consumed == overlap.
            # Original used `sents_consumed - 1` as the cap which was correct
            # but only when sents_consumed > 1; the guard is made explicit here.
            overlap = min(overlap_sentences, max(sents_consumed - 1, 0))
            advance = sents_consumed - overlap
            # Defensive: ensure we always make forward progress.
            start_idx = start_idx + max(advance, 1)
        else:
            # No sentences were collected (all were zero-length or we broke
            # early). Always advance to prevent an infinite loop.
            start_idx = max(start_idx + 1, idx)

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# TEMPLATE LOADER
# ─────────────────────────────────────────────────────────────────────────────


def load_template(template_path: str | None) -> dict:
    """Load a JSON template file, returning {} if not found."""
    if not template_path:
        return {}
    path = os.path.abspath(template_path)
    if not os.path.isfile(path):
        log.warning(
            "Template not found at %s — auto section detection will be used", path
        )
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# DOCUMENT PROCESSING
# ─────────────────────────────────────────────────────────────────────────────


def _process_one_doc(
    fpath: str,
    input_dir: str,
    chunk_size: int,
    min_content_words: int,
    overlap_sentences: int,
    template: dict,
) -> List[Chunk]:
    """Process a single document into chunks."""
    return chunk_document_file(
        fpath=fpath,
        input_dir=input_dir,
        chunk_size=chunk_size,
        min_content_words=min_content_words,
        overlap_sentences=overlap_sentences,
        template=template,
    )
    pp = PostProcessor()
    doc_name = os.path.relpath(fpath, input_dir)
    chunks: List[Chunk] = []

    try:
        blocks = (
            PdfLoader().load(fpath)
            if fpath.lower().endswith(".pdf")
            else DocxLoader().load(fpath)
        )
    except Exception as exc:
        log.error("Failed to load %s: %s", doc_name, exc)
        return chunks

    if not blocks:
        log.warning("No blocks extracted from %s", doc_name)
        return chunks

    # ── MODE 1: Template-based ────────────────────────────────────────────
    if template:
        try:
            slicer = SectionSlicer(template)
            slices = slicer.slice(blocks)

            for sec_cfg, sec_blocks in slices:
                if not sec_blocks:
                    continue
                sec_name = sec_cfg.get("name", "unknown")
                if not is_body_section_name(sec_name):
                    log.info("    Skipping section: %s", sec_name)
                    continue
                post_procs = sec_cfg.get("output", {}).get("post_processors", [])
                raw_lines = [pp.run(b.text, post_procs) for b in sec_blocks]
                body_lines = [ln for ln in raw_lines if is_body_line(ln)]
                section_text = "\n".join(body_lines).strip()
                if not section_text:
                    continue
                first_page = sec_blocks[0].page
                for raw in chunk_section_text(
                    section_text, chunk_size, min_content_words, overlap_sentences
                ):
                    if normalize_text_for_embedding(raw):
                        chunks.append(
                            Chunk(
                                id=str(uuid.uuid4()),
                                doc_name=doc_name,
                                page=first_page,
                                section_name=sec_name,
                                section_path=sec_name,
                                text=raw,
                            )
                        )

            if chunks:
                log.info(
                    "    → %d chunks (template) from %s", len(chunks), doc_name
                )
                return chunks

            # ✅ FIX 3: Log explicitly when template slicing succeeded but
            # produced 0 chunks (e.g. all sections were non-body). The original
            # silently fell through to auto-detection with no log message,
            # making it impossible to tell if auto-detection was a fallback
            # for a failure or an intentional choice.
            log.info(
                "    Template produced 0 chunks for %s — falling back to auto-detection.",
                doc_name,
            )

        except Exception as exc:
            log.warning(
                "    Template slicing failed for %s: %s — falling back to auto-detection.",
                doc_name,
                exc,
            )

    # ── MODE 2: Auto section detection ────────────────────────────────────
    sections = auto_detect_sections(blocks)
    log.info("    Auto-detected %d section(s) in %s", len(sections), doc_name)

    for sec_name, sec_page, sec_blocks in sections:
        if is_skip_heading(sec_name):
            log.info("    Skipping section: %s", sec_name)
            continue
        body_lines = [b.text for b in sec_blocks if is_body_line(b.text)]
        section_text = "\n".join(body_lines).strip()
        if not section_text:
            continue
        for raw in chunk_section_text(
            section_text, chunk_size, min_content_words, overlap_sentences
        ):
            if normalize_text_for_embedding(raw):
                chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        doc_name=doc_name,
                        page=sec_page,
                        section_name=sec_name,
                        section_path=sec_name,
                        text=raw,
                    )
                )

    log.info(
        "    → %d chunks (auto sections) from %s", len(chunks), doc_name
    )
    return chunks


def collect_chunks(
    input_dir: str,
    chunk_size: int = 150,
    min_content_words: int = 10,
    overlap_sentences: int = 2,
    template: dict | None = None,
    max_workers: int = 8,
) -> List[Chunk]:
    """
    Walk input_dir, process all PDF/DOCX files, and return a flat list of
    Chunk objects ready for embedding.
    """
    doc_paths: List[str] = []
    for root, _, files in os.walk(input_dir):
        for fname in sorted(files):
            lower = fname.lower()
            if lower.endswith(".pdf") or lower.endswith(".docx"):
                doc_paths.append(os.path.join(root, fname))

    if not doc_paths:
        log.warning("No PDF/DOCX files found in %s", input_dir)
        return []

    log.info("Found %d document(s) in %s", len(doc_paths), input_dir)

    # ✅ FIX 4: Collect results into a dict keyed by path so we can
    # re-sort by original document order after concurrent execution.
    # The original used `as_completed()` which returns futures in
    # non-deterministic completion order, making chunk ordering
    # non-reproducible across runs.
    results: Dict[str, List[Chunk]] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _process_one_doc,
                fp,
                input_dir,
                chunk_size,
                min_content_words,
                overlap_sentences,
                template or {},
            ): fp
            for fp in doc_paths
        }
        for future in as_completed(futures):
            fp = futures[future]
            try:
                results[fp] = future.result()
            except Exception as exc:
                log.error("Unexpected error processing %s: %s", fp, exc)
                results[fp] = []

    # Reassemble in deterministic document order.
    all_chunks: List[Chunk] = []
    for fp in doc_paths:
        all_chunks.extend(results.get(fp, []))

    log.info("Total chunks collected: %d", len(all_chunks))
    return all_chunks
