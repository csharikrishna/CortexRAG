"""
Module: metadata_extractor.py

Extracts structured metadata from PDF/DOCX documents using a JSON template.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from core.logger import log

# ✅ FIX 1: Correct module name — base class lives in loader.py, not docloader.py.
from loaders.loader import Block
from loaders.docxloader import DocxLoader
from loaders.pdfloader import PdfLoader
from utils.postprocessing import PostProcessor
from extractors.section_slicer import SectionSlicer
# ✅ FIX 2: Use get_settings() from config.py instead of the duplicate load_env()
# defined at the bottom of this file. load_env() bypassed the full config
# priority chain (override > OS env > .env > default).
from core.config import get_settings


def load_document(path: Path) -> list[Block]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PdfLoader().load(str(path))
    elif ext == ".docx":
        return DocxLoader().load(str(path))
    raise ValueError(f"Unsupported file type: {ext}")


# ══════════════════════════════════════════════════════════════════════════════
#  KEY-VALUE EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════


class KeyValueExtractor:
    """Handles extraction_mode = 'key_value'."""

    def __init__(self, pp: PostProcessor):
        self.pp = pp

    def extract(self, section_cfg: dict, blocks: list[Block]) -> dict[str, Any]:
        output_cfg = section_cfg.get("output", {})
        fields     = output_cfg.get("fields", [])
        post_procs = output_cfg.get("post_processors", [])

        full_text = " ".join(b.text for b in blocks)
        result: dict[str, Any] = {}

        for field_def in fields:
            fname = field_def.get("name", "unknown")
            value = self._extract_field(field_def, blocks, full_text)
            if value is not None:
                value = self.pp.run(str(value), post_procs)
            result[fname] = value

        return result

    def _extract_field(
        self, field_def: dict, blocks: list[Block], full_text: str
    ) -> str | None:
        strategies = field_def.get("extraction", {}).get("strategies", [])

        for strat in strategies:
            stype = strat.get("type", "")

            if stype == "label_colon_value":
                val = self._label_colon(
                    strat.get("labels", []),
                    blocks,
                    strat.get("case_sensitive", False),
                )
                if val:
                    return val

            elif stype == "regex":
                pattern = strat.get("pattern", "")
                group   = strat.get("capture_group", 0)
                try:
                    m = re.search(pattern, full_text, re.IGNORECASE)
                    if m:
                        return m.group(group).strip()
                except (re.error, IndexError):
                    pass

            elif stype == "heading_style":
                styles = [s.lower() for s in strat.get("styles", [])]
                font_c = strat.get("font", {})
                for blk in blocks:
                    if blk.style.lower() in styles:
                        if font_c.get("bold") and not blk.bold:
                            continue
                        return blk.text.strip()

            elif stype == "semantic":
                for blk in blocks[:20]:
                    if blk.bold and 5 < len(blk.text) < 200:
                        return blk.text.strip()

        return None

    def _label_colon_value(
        self, labels: list[str], blocks: list[Block], case_sens: bool
    ) -> str | None:
        norm        = (lambda s: s) if case_sens else (lambda s: s.lower())
        norm_labels = [norm(lbl) for lbl in labels]

        # ✅ FIX 3: Pre-compile one regex per label OUTSIDE the block loop.
        # The original compiled a new pattern inside the double loop over
        # blocks × labels — up to 10,000+ compilations for 1,000 blocks × 10
        # labels. Compiling once per label reduces this to O(labels) up front.
        compiled_pats = [
            re.compile(
                rf"{re.escape(lbl)}\s*[:\-]\s*(.+?)(?:\s*$|\s{{2,}})",
                re.IGNORECASE,
            )
            for lbl in labels
        ]

        # ✅ FIX 4: `norm_label` from zip(labels, norm_labels) was assigned in
        # the original but never used inside the loop body (the regex used the
        # original label via re.escape, not norm_label). Removed the unused
        # variable; iterate with compiled_pats directly.
        for i, blk in enumerate(blocks):
            text = blk.text

            for pat in compiled_pats:
                m = pat.search(text)
                if m:
                    return m.group(1).strip()

            if norm(text.rstrip(":").strip()) in norm_labels:
                if i + 1 < len(blocks):
                    candidate = blocks[i + 1].text.strip()
                    if candidate and ":" not in candidate[:30]:
                        return candidate

        return None

    _label_colon = _label_colon_value


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY-LIST EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════


class EntryListExtractor:
    """Handles extraction_mode = 'entry_list'."""

    def __init__(self, pp: PostProcessor):
        self.pp = pp

    def extract(self, section_cfg: dict, blocks: list[Block]) -> list[dict]:
        output_cfg   = section_cfg.get("output", {})
        entry_list   = output_cfg.get("entry_list", {})
        post_procs   = output_cfg.get("post_processors", [])
        entry_pat    = entry_list.get("entry_pattern", {})
        regex_str    = entry_pat.get("regex", "")
        flags_str    = entry_pat.get("flags", "m")
        named_groups = entry_pat.get("named_groups", {})

        re_flags = 0
        if "i" in flags_str: re_flags |= re.IGNORECASE
        if "m" in flags_str: re_flags |= re.MULTILINE

        try:
            compiled = re.compile(regex_str, re_flags)
        except re.error as exc:
            log.warning("entry_list regex error: %s", exc)
            return []

        # ✅ FIX 5: Define _add_leaders OUTSIDE the block loop.
        # The original defined this closure on every iteration of `for blk in blocks`,
        # creating a new function object per block with no benefit.
        def _add_leaders(m: re.Match) -> str:
            title = m.group("title")
            page  = m.group("page")
            return f"{title} " + "." * 6 + f" {page}"

        _page_re = re.compile(r"(?P<title>.+?)\s+(?P<page>\d+)\s*$")

        entries: list[dict] = []

        for blk in blocks:
            text = self.pp.run(blk.text, post_procs)

            normalised_tabs = re.sub(r"\t+", " " + "." * 6 + " ", text)

            leaderised = text
            if _page_re.search(text):
                leaderised = _page_re.sub(_add_leaders, text)

            for candidate in (text, normalised_tabs, leaderised):
                m = compiled.match(candidate) or compiled.search(candidate)
                if m:
                    entry: dict = {}
                    for gname, gdef in named_groups.items():
                        try:
                            raw = m.group(gname) or ""
                        except IndexError:
                            raw = ""
                        vtype = gdef.get("value_type", "string")
                        if vtype == "integer":
                            raw = raw.strip()
                            try:
                                entry[gname] = int(raw)
                            except ValueError:
                                entry[gname] = raw
                        else:
                            entry[gname] = self.pp.run(raw, post_procs)
                    if entry:
                        entries.append(entry)
                    break

        # ✅ FIX 6: Use set for O(1) deduplication instead of list O(n).
        # The original used `if key not in seen` on a list, giving O(n) per
        # lookup — O(n²) total for n entries.
        seen: set[str] = set()
        deduped: list[dict] = []
        for e in entries:
            key = json.dumps(e, sort_keys=True)
            if key not in seen:
                seen.add(key)
                deduped.append(e)

        return deduped


# ══════════════════════════════════════════════════════════════════════════════
#  HEADING-TREE EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════


class HeadingTreeExtractor:
    """Handles extraction_mode = 'heading_tree'."""

    def __init__(self, pp: PostProcessor):
        self.pp = pp

    def extract(self, section_cfg: dict, blocks: list[Block]) -> list[dict]:
        output_cfg   = section_cfg.get("output", {})
        heading_tree = output_cfg.get("heading_tree", {})
        levels_cfg   = heading_tree.get("levels", [])

        level_matchers: list[dict] = []
        for lv in sorted(levels_cfg, key=lambda x: x.get("level", 99)):
            det = lv.get("detection", {})
            pat = det.get("text_pattern", "")
            try:
                compiled_pat = re.compile(pat, re.IGNORECASE) if pat else None
            except re.error:
                compiled_pat = None
            level_matchers.append({
                "level":     lv["level"],
                "name":      lv.get("name", f"heading_{lv['level']}"),
                "styles":    [s.lower() for s in det.get("styles", [])],
                "font":      det.get("font", {}),
                "alignment": det.get("alignment", ""),
                "pattern":   compiled_pat,
            })

        def classify_block(blk: Block) -> int | None:
            for lm in level_matchers:
                # ✅ FIX 7: Rewritten classify_block logic.
                # The original had a deeply nested if/else where a block with
                # the WRONG style but font_size == 0 would BYPASS the style
                # check entirely (because the skip was guarded by
                # `if blk.font_size > 0`). This caused blocks that didn't
                # match any configured style to be incorrectly classified.
                # Correct logic: if styles are configured, the style MUST match.
                # Font attributes are then checked independently.
                if lm["styles"] and blk.style.lower() not in lm["styles"]:
                    continue
                if not self._font_matches(blk, lm["font"]):
                    continue
                if lm["alignment"] and blk.alignment != lm["alignment"]:
                    continue
                if lm["pattern"] and not lm["pattern"].match(blk.text.strip()):
                    continue
                return lm["level"]
            return None

        def make_node(blk: Block, level: int) -> dict:
            name = next(
                (lm["name"] for lm in level_matchers if lm["level"] == level),
                f"heading_{level}",
            )
            return {name: blk.text, "children": []}

        root:  list[dict]             = []
        stack: list[tuple[int, dict]] = []

        for blk in blocks:
            level = classify_block(blk)
            if level is None:
                continue
            node = make_node(blk, level)
            while stack and stack[-1][0] >= level:
                stack.pop()
            if not stack:
                root.append(node)
            else:
                stack[-1][1]["children"].append(node)
            stack.append((level, node))

        return root

    def _font_matches(self, blk: Block, font_cfg: dict) -> bool:
        if not font_cfg:
            return True
        size_min = font_cfg.get("size_min")
        size_max = font_cfg.get("size_max")
        req_bold = font_cfg.get("bold")
        if size_min and blk.font_size > 0 and blk.font_size < size_min:
            return False
        if size_max and blk.font_size > 0 and blk.font_size > size_max:
            return False
        if req_bold is not None and blk.bold != req_bold:
            return False
        return True


# ══════════════════════════════════════════════════════════════════════════════
#  DOCUMENT EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════


class DocumentExtractor:
    """Extracts structured metadata from a document using a JSON template."""

    # ✅ FIX 8: Changed __init__ signature from `template: dict` to
    # `template_path: str`. main.py calls DocumentExtractor(template_path=...)
    # but the original expected a pre-loaded dict — raising TypeError at runtime.
    def __init__(self, template_path: str) -> None:
        if not template_path:
            raise ValueError("template_path must be a non-empty path string.")
        path = Path(template_path)
        if not path.is_file():
            raise FileNotFoundError(f"Template file not found: {template_path}")
        with path.open("r", encoding="utf-8") as f:
            self.template = json.load(f)
        self.slicer = SectionSlicer(self.template)
        self.pp     = PostProcessor()

    # ✅ FIX 9: Changed extract() signature from `(doc_path: Path)` to
    # `(blocks: list[Block], context: dict | None)`. main.py calls:
    #   extractor.extract(blocks, {"document_name": path.name})
    # The original signature took a path and loaded the document internally,
    # which meant blocks could never be passed in and TypeError was raised.
    def extract(
        self,
        blocks: list[Block],
        context: dict | None = None,
    ) -> dict:
        context  = context or {}
        doc_name = context.get("document_name", "unknown")

        log.info("Extracting: %s  (%d blocks)", doc_name, len(blocks))

        slices = self.slicer.slice(blocks)

        output: dict[str, Any] = {
            "document_info": {
                "document_name": doc_name,
                "template_id":   self.template.get("template_id"),
                "template_ver":  self.template.get("version"),
                "total_blocks":  len(blocks),
                "total_pages":   max((b.page for b in blocks), default=0),
            },
            # ✅ FIX 10: Pre-populate top-level "references" key so that
            # graph.push_document() (which expects this key) always gets a
            # valid list rather than KeyError.
            "references": [],
            "sections":   {},
        }

        for sec_cfg, sec_blocks in slices:
            name = sec_cfg["name"]
            mode = sec_cfg.get("output", {}).get("extraction_mode", "raw_text")

            log.info("  Section %-30s  blocks=%d  mode=%s",
                     name, len(sec_blocks), mode)

            if not sec_blocks:
                output["sections"][name] = None
                continue

            if mode == "key_value":
                extracted = KeyValueExtractor(self.pp).extract(sec_cfg, sec_blocks)
            elif mode == "entry_list":
                extracted = EntryListExtractor(self.pp).extract(sec_cfg, sec_blocks)
            elif mode == "heading_tree":
                extracted = HeadingTreeExtractor(self.pp).extract(sec_cfg, sec_blocks)
            else:
                post_procs = sec_cfg.get("output", {}).get("post_processors", [])
                raw        = "\n".join(b.text for b in sec_blocks)
                extracted  = self.pp.run(raw, post_procs)

            output["sections"][name] = extracted

        self._extract_references(slices, output)
        return output

    def _extract_references(
        self,
        slices: list[tuple[dict, list[Block]]],
        output: dict[str, Any],
    ) -> None:
        opts = self.template.get("extraction_options", {})
        if not opts.get("extract_references", False):
            return

        ref_cfg      = self.template.get("reference_extraction") or {}
        section_name = ref_cfg.get("section")

        patterns_cfg = ref_cfg.get("patterns")
        if not patterns_cfg:
            single       = ref_cfg.get("pattern")
            patterns_cfg = [single] if single else []

        if not section_name or not patterns_cfg:
            log.warning(
                "extract_references enabled but reference_extraction config is incomplete"
            )
            return

        ref_blocks: list[Block] | None = None
        for sec_cfg, sec_blocks in slices:
            if sec_cfg.get("name") == section_name:
                ref_blocks = sec_blocks
                break

        if not ref_blocks:
            return

        text = "\n".join(b.text for b in ref_blocks)
        refs: list[dict[str, str]] = []

        for pat_cfg in patterns_cfg:
            if not pat_cfg:
                continue
            regex_str = pat_cfg.get("regex", "")
            if not regex_str:
                continue
            flags_str = pat_cfg.get("flags", "im")

            re_flags = 0
            if "i" in flags_str: re_flags |= re.IGNORECASE
            if "m" in flags_str: re_flags |= re.MULTILINE
            if "s" in flags_str: re_flags |= re.DOTALL

            try:
                compiled = re.compile(regex_str, re_flags)
            except re.error as exc:
                log.warning("reference_extraction regex error: %s", exc)
                continue

            for m in compiled.finditer(text):
                doc_id   = (m.groupdict().get("document_id")   or "").strip()
                doc_name = (m.groupdict().get("document_name") or "").strip()
                if not doc_id and m.lastindex:
                    try:
                        doc_id = (m.group(1) or "").strip()
                        if m.lastindex >= 2:
                            doc_name = (m.group(2) or "").strip()
                    except IndexError:
                        pass
                if doc_id or doc_name:
                    refs.append({
                        "document_id":   doc_id   or None,
                        "document_name": doc_name or None,
                    })

        post_procs = ref_cfg.get("post_processors", [])

        def _clean_specials(value: str) -> str:
            value = re.sub(r"[^\w\s\-\_,.:/()]", "", value.strip())
            return re.sub(r"\s+", " ", value).strip()

        for proc in post_procs:
            if proc.get("type") == "strip_special_chars":
                for r in refs:
                    for key in ("document_id", "document_name"):
                        v = r.get(key)
                        if not isinstance(v, str) or not v:
                            continue
                        cleaned = _clean_specials(v)
                        if key == "document_name":
                            cleaned = re.sub(r"^[\s:,\-]+", "", cleaned)
                        r[key] = cleaned

        merged:   dict[str | None, dict[str, str | None]] = {}
        url_seen: set[str] = set()

        for r in refs:
            doc_id   = r.get("document_id")
            doc_name = r.get("document_name")
            if doc_id:
                existing = merged.get(doc_id)
                if existing is None:
                    merged[doc_id] = {"document_id": doc_id, "document_name": doc_name}
                elif doc_name:
                    # Only overwrite if we now have a name and didn't before.
                    existing["document_name"] = existing["document_name"] or doc_name
            elif doc_name:
                if doc_name in url_seen:
                    continue
                url_seen.add(doc_name)
                merged[f"__url__{len(url_seen)}"] = {
                    "document_id":   None,
                    "document_name": doc_name,
                }

        # ✅ FIX 10 (continued): Store at top-level "references" key, not
        # under sections["references"]. graph.push_document() expects the
        # key at the top level. The original stored under sections, which
        # silently produced an empty top-level references list in all cases.
        output["references"] = list(merged.values())


# ══════════════════════════════════════════════════════════════════════════════
#  BATCH PROCESSING
# ══════════════════════════════════════════════════════════════════════════════


def batch_extract(
    doc_paths:     list[Path],
    template_path: str,
    max_workers:   int = 10,
) -> list[dict]:
    """
    Run DocumentExtractor over multiple documents in parallel.

    Parameters
    ----------
    doc_paths     : List of document paths (PDF or DOCX).
    template_path : Path to the JSON template file.
    max_workers   : Maximum concurrent threads (default 10).

    Returns
    -------
    List of extract() result dicts, one per document, in input order.
    Failures are stored under an 'error' key so remaining docs continue.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # ✅ FIX 11: batch_extract previously accepted `template: dict` and
    # passed it directly to DocumentExtractor(template). After fixing
    # DocumentExtractor to accept template_path, the signature here is
    # updated to accept `template_path: str` for consistency.
    extractor = DocumentExtractor(template_path)

    def _run_one(path: Path) -> dict:
        try:
            blocks = load_document(path)
            return extractor.extract(blocks, {"document_name": path.name})
        except Exception as exc:
            log.error("batch_extract: failed on '%s': %s", path.name, exc)
            return {"document_info": {"document_name": path.name}, "error": str(exc)}

    results: list[dict] = [None] * len(doc_paths)  # type: ignore[list-item]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_one, p): i for i, p in enumerate(doc_paths)}
        for future in as_completed(future_map):
            results[future_map[future]] = future.result()

    log.info(
        "batch_extract complete: %d/%d succeeded",
        sum(1 for r in results if "error" not in r),
        len(results),
    )
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  NEO4J INTEGRATION
# ══════════════════════════════════════════════════════════════════════════════


def push_all_to_neo4j(results: list[dict]) -> None:
    """Push a list of DocumentExtractor.extract() results into Neo4j."""
    from databases.graphdb import Neo4jGraph

    # ✅ FIX 2 (continued): Use get_settings() from config.py, which respects
    # the full override > OS env > .env priority chain. The original called a
    # local load_env() that only read the .env file and ignored OS env vars.
    settings = get_settings()

    if not settings.neo4j_password:
        log.warning("neo4j_password not set — skipping Neo4j push")
        return

    with Neo4jGraph(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
    ) as graph:
        # ✅ FIX 12: Log a prominent WARNING before graph.clear() so operators
        # are never surprised by ALL Neo4j data being deleted silently.
        log.warning(
            "push_all_to_neo4j: calling graph.clear() — "
            "ALL existing Neo4j data will be DELETED before pushing %d result(s).",
            len(results),
        )
        graph.clear()
        for result in results:
            graph.push_document(result)

    log.info("Neo4j push complete. Open: http://localhost:7474")
