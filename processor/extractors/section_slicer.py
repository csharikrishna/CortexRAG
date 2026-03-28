"""
section_slicer.py
=================
Reads the template to understand where each section starts and ends.
Walks through document blocks from top to bottom in sequence order
without overlapping. Cuts the blocks into labelled section slices,
each containing only the blocks belonging to that section.
"""

from __future__ import annotations

from core.logger import log

# ✅ FIX 1: Correct module name — base class lives in loader.py, not docloader.py.
# The original would raise ModuleNotFoundError at startup (same issue fixed
# in boundary_matcher.py, docxloader.py, pdfloader.py, and metadata_extractor.py).
from loaders.loader import Block
from extractors.boundary_matcher import BoundaryMatcher


class SectionSlicer:
    """
    Given the full list of blocks and the template, determines the start/end
    block indices for every section and returns sliced block lists.
    """

    def __init__(self, template: dict):
        self.template = template
        self.matcher  = BoundaryMatcher()

    def slice(self, blocks: list[Block]) -> list[tuple[dict, list[Block]]]:
        """
        Returns list of (section_cfg, block_slice) in template sequence order.
        Each slice is non-overlapping and forward-only.
        """
        sections = sorted(
            self.template.get("sections", []),
            key=lambda s: s["sequence"],
        )
        total = len(blocks)

        results:     list[tuple[dict, list[Block]]] = []
        search_from: int = 0

        for sec in sections:
            boundary    = sec.get("boundary", {})
            start_conf  = boundary.get("start")
            end_conf    = boundary.get("end")
            end_default = boundary.get("end_default", "end_of_document")

            # Resolve start: search from the end of the previous section.
            if start_conf:
                start_idx = self.matcher.match(start_conf, blocks, search_from)
            else:
                start_idx = search_from if search_from < total else None

            if start_idx is None:
                if sec.get("always_present", False):
                    log.warning(
                        "Section '%s' (always_present) could not be located.",
                        sec["name"],
                    )
                results.append((sec, []))
                continue

            # Resolve end: search starts one block AFTER the section start
            # so the end boundary is never the same block as the start.
            end_idx: int | None = None

            if end_conf:
                end_idx = self.matcher.match(end_conf, blocks, start_idx + 1)

            if end_idx is None:
                if end_default == "end_of_document":
                    end_idx = total
                elif end_default == "end_of_page":
                    current_page = blocks[start_idx].page
                    for j in range(start_idx + 1, total):
                        if blocks[j].page > current_page:
                            end_idx = j
                            break
                    if end_idx is None:
                        end_idx = total
                else:
                    # Unknown end_default — treat as end_of_document.
                    log.warning(
                        "Section '%s': unknown end_default '%s' — using end_of_document.",
                        sec["name"],
                        end_default,
                    )
                    end_idx = total

            # Clamp to valid range.
            start_idx = max(0, start_idx)
            end_idx   = min(end_idx, total)

            # ✅ FIX 3: Guard against end_idx < start_idx.
            # BoundaryMatcher.match() applies a configurable line offset
            # (offset.get("lines", 0)) to the raw match position. A negative
            # offset can push the resolved end index BELOW start_idx, producing
            # a nonsensical backward slice (blocks[50:30] → []) with no
            # diagnostic. Clamp end_idx to at least start_idx and warn.
            if end_idx < start_idx:
                log.warning(
                    "Section '%s': resolved end_idx (%d) < start_idx (%d) "
                    "(likely a negative line offset). Clamping to start_idx.",
                    sec["name"],
                    end_idx,
                    start_idx,
                )
                end_idx = start_idx

            sliced = blocks[start_idx:end_idx]
            results.append((sec, sliced))

            # Advance so the next section never re-claims these blocks.
            search_from = end_idx

        return results
