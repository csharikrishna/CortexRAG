"""
postprocessing.py
=================
PostProcessor takes messy extracted text and makes it clean and
consistent before further processing.
"""

from __future__ import annotations

import re

# ✅ FIX 1: Add missing logger import.
# The original had no `log` import, making it impossible to emit warnings
# from _any_ processor branch. Needed for Fix 2 below.
from core.logger import log

try:
    from dateutil import parser as dateutil_parser
    HAS_DATEUTIL = True
except ImportError:
    dateutil_parser = None
    HAS_DATEUTIL = False


class PostProcessor:
    """Applies a post_processors list to a text string."""

    def run(self, text: str, processors: list[dict]) -> str:
        for proc in processors:
            ptype = proc.get("type", "")
            if ptype == "strip_whitespace":
                text = " ".join(text.split())

            elif ptype == "normalize_dates":
                text = self._normalize_dates(text)

            elif ptype == "regex_replace":
                pat = proc.get("pattern", "")
                rep = proc.get("replacement", "")

                # ✅ FIX 2: Respect optional `flags` key in the processor config.
                # The original always used default flags (0), so templates that
                # configured `{"type": "regex_replace", "flags": "i", ...}` had
                # their flags silently ignored — case-insensitive patterns would
                # behave as case-sensitive with no error or warning.
                flags_str = proc.get("flags", "")
                re_flags  = 0
                if "i" in flags_str: re_flags |= re.IGNORECASE
                if "m" in flags_str: re_flags |= re.MULTILINE
                if "s" in flags_str: re_flags |= re.DOTALL

                try:
                    text = re.sub(pat, rep, text, flags=re_flags)
                except re.error as exc:
                    # ✅ FIX 3: Log the bad pattern instead of swallowing it silently.
                    # The original `except re.error: pass` left no trace in the
                    # logs when a broken regex was deployed, making template bugs
                    # almost impossible to diagnose.
                    log.warning(
                        "PostProcessor regex_replace: invalid pattern %r — skipping. Error: %s",
                        pat,
                        exc,
                    )

            elif ptype == "remove_page_numbers":
                text = re.sub(r"\s*\d+\s*$", "", text, flags=re.MULTILINE)

            else:
                # ✅ FIX 4: Warn on unknown processor types instead of silently
                # skipping them. A typo like `"strip_whitespaces"` would
                # previously produce no output and no diagnostic.
                log.warning(
                    "PostProcessor: unknown processor type %r — skipping.", ptype
                )

        return text

    def _normalize_dates(self, text: str) -> str:
        if not HAS_DATEUTIL:
            return text
        date_pat = re.compile(
            r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}[\/\-]\d{2}[\/\-]\d{2}|"
            r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})\b",
            re.IGNORECASE,
        )

        def replace_date(m: re.Match) -> str:
            try:
                dt = dateutil_parser.parse(m.group(), dayfirst=True)
                return dt.strftime("%Y-%m-%d")
            except Exception:
                return m.group()

        return date_pat.sub(replace_date, text)
