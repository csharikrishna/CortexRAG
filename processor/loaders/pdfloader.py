"""
Module: pdfloader.py
Extract blocks from a PDF file using pdfplumber.
"""

from pathlib import Path
from typing import Union

# ✅ FIX 4 (same as docxloader): Correct module name from docloader → loader.
from loaders.loader import DocumentLoader, Block
from core.logger import log

try:
    import pdfplumber
except ImportError:
    pdfplumber = None  # type: ignore[assignment]


class PdfLoader(DocumentLoader):
    """Load a PDF document and return the blocks."""

    # Heuristic: font names containing these substrings are bold.
    _BOLD_HINTS = ("bold", "bd", "-b", "heavy", "black", "demi", "semibold")

    def load(self, path: Union[str, Path]) -> list[Block]:
        if pdfplumber is None:
            raise RuntimeError(
                "pdfplumber is not installed. Run: pip install pdfplumber"
            )

        blocks: list[Block] = []
        with pdfplumber.open(str(path)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                blocks.extend(self._page_to_lines(page, page_num))
        return blocks

    def _page_to_lines(self, page, page_num: int) -> list[Block]:
        """Convert a pdfplumber page to a list of Blocks."""
        chars = page.chars
        if not chars:
            return []

        page_width = page.width
        left_margin = page_width * 0.12
        # ✅ FIX 6: Removed `right_margin = page_width * 0.88` — it was
        # computed on every call but never read. Dead variable.

        chars_sorted = sorted(chars, key=lambda c: (round(c["top"], 1), c["x0"]))

        lines: list[list[dict]] = []
        current_line: list[dict] = []
        last_top: float | None = None

        for ch in chars_sorted:
            top = round(ch["top"], 1)
            if last_top is None or abs(top - last_top) <= 3:
                current_line.append(ch)
                last_top = top
            else:
                if current_line:
                    lines.append(current_line)
                current_line = [ch]
                last_top = top
        if current_line:
            lines.append(current_line)

        blocks: list[Block] = []
        for line_chars in lines:
            text = "".join(c["text"] for c in line_chars).strip()
            if not text:
                continue

            # Representative char = first non-space char in the line.
            rep = next((c for c in line_chars if c["text"].strip()), line_chars[0])
            fontname: str = rep.get("fontname", "") or ""
            fontsize: float = float(rep.get("size", 0) or 0)
            bold: bool = any(h in fontname.lower() for h in self._BOLD_HINTS)

            # Alignment heuristic based on line midpoint vs page midpoint.
            x0 = min(c["x0"] for c in line_chars)
            x1 = max(c["x1"] for c in line_chars)
            mid = (x0 + x1) / 2
            page_mid = page_width / 2

            if abs(mid - page_mid) < page_width * 0.08:
                alignment = "center"
            elif x0 > page_width * 0.45:
                alignment = "right"
            else:
                alignment = "left"

            blocks.append(Block(
                text=text,
                page=page_num,
                font_name=fontname,
                font_size=fontsize,
                bold=bold,
                alignment=alignment,
                indent_left=max(0.0, x0 - left_margin),
            ))

        return blocks
