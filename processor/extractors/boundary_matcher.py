"""
boundary_matcher.py
===================
Evaluates a boundary_anchor config object against a list of Block objects
and returns the index of the matching block (or None if no match).
"""

from __future__ import annotations

import re
from typing import Optional

from core.logger import log

# ✅ FIX 1: Correct module name — base class lives in loader.py, not docloader.py.
# The original import would raise ModuleNotFoundError at startup.
from loaders.loader import Block


class BoundaryMatcher:
    """
    Evaluates a boundary_anchor config object against a list of Block objects
    and returns the index of the matching block (or None if no match).
    """

    def match(self, anchor: dict, blocks: list[Block], search_from: int = 0) -> int | None:
        """
        Entry point for resolving a boundary anchor against a list of blocks.

        Only the high-level `"ruleset"` shape is supported for section boundaries.
        Legacy `"strategy" + "params"` anchors are no longer evaluated.
        """
        offset = anchor.get("offset", {})

        ruleset = anchor.get("ruleset")
        if not ruleset:
            log.warning("Boundary anchor without 'ruleset' is no longer supported")
            return None

        idx = self._ruleset(ruleset, blocks, search_from)

        if idx is not None:
            line_off = int(offset.get("lines", 0))
            idx = max(0, min(len(blocks) - 1, idx + line_off))

        return idx

    # ── Low-level matchers ────────────────────────────────────────────────────

    def _page_number(self, params: dict, blocks: list[Block], start: int) -> int | None:
        target_page: int | None = params.get("page")
        relative: str | None = params.get("relative")   # "first" | "last"
        target_line: int = params.get("line", 1)

        if relative == "first":
            target_page = 1
        elif relative == "last":
            target_page = max((b.page for b in blocks), default=1)

        if target_page is None:
            return None

        page_blocks = [i for i, b in enumerate(blocks) if b.page == target_page]
        if not page_blocks:
            return None

        line_idx = target_line - 1
        if line_idx < len(page_blocks):
            return page_blocks[line_idx]
        return page_blocks[-1]

    def _keyword(self, params: dict, blocks: list[Block], start: int) -> int | None:
        keywords  = params.get("keywords", [])
        mode      = params.get("match_mode", "contains")
        case_sens = params.get("case_sensitive", False)
        occurrence = int(params.get("occurrence", 1))

        if not keywords:
            return None

        # Pre-normalise text and keywords for efficient matching.
        texts   = [blk.text if case_sens else blk.text.lower() for blk in blocks]
        needles = keywords if case_sens else [k.lower() for k in keywords]

        hit_indices: list[int] = []

        for needle in needles:
            for i in range(start, len(blocks)):
                text = texts[i]

                if mode == "exact":
                    matched = text == needle
                elif mode == "contains":
                    matched = needle in text
                elif mode == "starts_with":
                    matched = text.startswith(needle)
                elif mode == "ends_with":
                    matched = text.endswith(needle)
                else:
                    matched = needle in text

                if matched:
                    hit_indices.append(i)
                    # ✅ FIX 2: Add early-exit for positive occurrence targets,
                    # matching the behaviour already present in _regex().
                    # The original collected ALL hits across ALL keywords before
                    # filtering — O(n*m) even when the answer was found early.
                    # De-duplicate on the fly by checking against already-seen
                    # indices before counting toward occurrence.
                    unique_so_far = sorted(dict.fromkeys(hit_indices))
                    if occurrence > 0 and len(unique_so_far) >= occurrence:
                        return unique_so_far[occurrence - 1]

        if not hit_indices:
            return None

        # Reached here only when occurrence == -1 (last match) or occurrence
        # was not satisfied above (shouldn't happen, but kept as safety net).
        ordered_unique = sorted(dict.fromkeys(hit_indices))

        if occurrence == -1:
            return ordered_unique[-1]

        if occurrence > 0 and len(ordered_unique) >= occurrence:
            return ordered_unique[occurrence - 1]

        return None

    def _regex(self, params: dict, blocks: list[Block], start: int) -> int | None:
        pattern    = params.get("pattern", "")
        flags_str  = params.get("flags", "im")
        # ✅ FIX 3: Removed dead variable `target = params.get("match_target", "line")`.
        # It was read from params on every call but never used anywhere in this method.
        occurrence = int(params.get("occurrence", 1))

        re_flags = 0
        if "i" in flags_str: re_flags |= re.IGNORECASE
        if "m" in flags_str: re_flags |= re.MULTILINE
        if "s" in flags_str: re_flags |= re.DOTALL

        try:
            compiled = re.compile(pattern, re_flags)
        except re.error as exc:
            log.warning("Bad regex pattern %r: %s", pattern, exc)
            return None

        hits: list[int] = []
        for i, blk in enumerate(blocks):
            if i < start:
                continue
            if compiled.search(blk.text):
                hits.append(i)
                if occurrence > 0 and len(hits) == occurrence:
                    return i

        if occurrence == -1 and hits:
            return hits[-1]
        return None

    # ── Ruleset evaluation ────────────────────────────────────────────────────

    def _ruleset(self, ruleset: dict, blocks: list[Block], start: int) -> int | None:
        """
        Evaluate a high-level boundary ruleset of the form:

        {
            "mode": "one_of" | "all_of",
            "rules": [
                {"type": "...", ...},
                ...
            ]
        }

        - one_of: returns the EARLIEST block index among ALL matching rules.
        - all_of: returns the LATEST block index; all rules must match.
        """
        mode  = str(ruleset.get("mode", "one_of")).lower()
        rules = ruleset.get("rules", [])

        if not rules:
            return None

        if mode == "all_of":
            # All conditions must match; return the MAX index (latest position).
            indices: list[int] = []
            for rule in rules:
                idx = self._match_rule(rule, blocks, start)
                if idx is None:
                    return None
                indices.append(idx)
            return max(indices) if indices else None

        # ✅ FIX 4: "one_of" — return the EARLIEST (minimum) block index across
        # ALL matching rules, not just the index from the first rule that fires.
        #
        # The original code returned on the first rule that matched in list order:
        #   for rule in rules:
        #       if idx is not None: return idx        ← first-rule-wins
        #
        # This contradicts the docstring ("earliest block index") and produces
        # wrong section boundaries whenever a lower-priority rule matches a
        # block that appears earlier in the document than the first rule's match.
        # Example: rule-1 matches block 50, rule-2 matches block 5 →
        #   old code returns 50 (wrong), fixed code returns 5 (correct).
        matched_indices: list[int] = []
        for rule in rules:
            idx = self._match_rule(rule, blocks, start)
            if idx is not None:
                matched_indices.append(idx)

        return min(matched_indices) if matched_indices else None

    def _match_rule(self, rule: dict, blocks: list[Block], start: int) -> int | None:
        """
        Resolve a single high-level rule. Supported rule types map onto the
        existing low-level strategies to keep behaviour consistent.
        """
        rtype = rule.get("type", "")

        # ── Page-based rules ──────────────────────────────────────────────────

        if rtype == "on_page":
            params = {
                "page": rule.get("page"),
                "line": rule.get("line", 1),
            }
            return self._page_number(params, blocks, start)

        if rtype == "after_page":
            target_page = rule.get("page")
            if target_page is None:
                return None
            for i, blk in enumerate(blocks):
                if i < start:
                    continue
                if blk.page > target_page:
                    return i
            return None

        if rtype == "before_page":
            target_page = rule.get("page")
            if target_page is None:
                return None
            # ✅ FIX 5: "before_page N" must return the LAST block whose page
            # is STRICTLY LESS THAN N, not the first block on page N.
            # The original delegated to _page_number(page=N, line=1) which
            # returned the first line OF page N — semantically the opposite
            # of "before page N".
            last_before: int | None = None
            for i, blk in enumerate(blocks):
                if i < start:
                    continue
                if blk.page < target_page:
                    last_before = i
                else:
                    break
            return last_before

        # ── Text-visibility rules ─────────────────────────────────────────────

        if rtype == "on_first_visible_text":
            for i, blk in enumerate(blocks):
                if i < start:
                    continue
                if blk.text and blk.text.strip():
                    return i
            return None

        if rtype == "after_first_visible_text":
            base = dict(rule)
            base["type"] = "on_first_visible_text"
            idx = self._match_rule(base, blocks, start)
            if idx is None:
                return None
            if idx + 1 >= len(blocks):
                log.debug("after_first_visible_text: no block after index %d", idx)
                return None
            return idx + 1

        # ── Specific text (keyword) rules ─────────────────────────────────────

        if rtype in {"specific_text", "after_specific_text", "before_specific_text"}:
            texts: list[str] = []
            if rule.get("text"):
                texts.append(rule["text"])
            texts.extend(rule.get("texts", []))

            if not texts:
                return None

            params = {
                "keywords": texts,
                "match_mode": rule.get("match_mode", "exact"),
                "case_sensitive": rule.get("case_sensitive", False),
                "occurrence": rule.get("occurrence", 1),
            }

            idx = self._keyword(params, blocks, start)
            if idx is None:
                return None

            if rtype == "after_specific_text":
                if idx + 1 >= len(blocks):
                    log.debug("after_specific_text: no block after index %d", idx)
                    return None
                return idx + 1
            # "specific_text" and "before_specific_text" both return the match itself.
            return idx

        # ── Regex-based rules ─────────────────────────────────────────────────

        if rtype in {"regex", "after_regex", "before_regex"}:
            params = {
                "pattern":      rule.get("pattern", ""),
                "flags":        rule.get("flags", "im"),
                "match_target": rule.get("match_target", "line"),
                "occurrence":   rule.get("occurrence", 1),
            }
            idx = self._regex(params, blocks, start)
            if idx is None:
                return None

            if rtype == "after_regex":
                if idx + 1 >= len(blocks):
                    log.debug("after_regex: no block after index %d", idx)
                    return None
                return idx + 1
            # "regex" and "before_regex" both return the match index itself.
            return idx

        # ── Section-based rules ───────────────────────────────────────────────

        if rtype == "after_section":
            return start

        # ── Table-based rules (not supported with current Block model) ─────────

        if rtype in {
            "on_first_visible_table",
            "on_nth_visible_table",
            "on_last_visible_table",
            "after_first_visible_table",
            "after_nth_visible_table",
            "after_last_visible_table",
        }:
            log.debug(
                "Boundary rule type '%s' (table-based) not yet supported.", rtype
            )
            return None

        log.warning("Unknown boundary rule type: %s — skipping", rtype)
        return None
