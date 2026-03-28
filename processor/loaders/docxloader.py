"""
Module: docxloader.py
Extract blocks from a DOCX file using python-docx.
"""

# ✅ FIX 3: Guard the import with try/except so that DocxDocument is None
# when python-docx is missing. The original code imported DocxDocument
# directly (which raises ImportError immediately on missing package) but
# then guarded with `if DocxDocument is None` — a check that could NEVER
# be True given the unconditional import above it. The guard was dead code.
try:
    from docx import Document as DocxDocument
    from docx.oxml.ns import qn
except ImportError:
    DocxDocument = None  # type: ignore[assignment]
    qn = None  # type: ignore[assignment]

from pathlib import Path
from typing import Union

# ✅ FIX 4: Correct module name. The base class lives in loader.py,
# not docloader.py. The original import would raise ModuleNotFoundError
# at startup.
from loaders.loader import DocumentLoader, Block


class DocxLoader(DocumentLoader):
    """Extract blocks from a DOCX using python-docx."""

    _ALIGN_MAP = {
        "CENTER": "center",
        "RIGHT": "right",
        "JUSTIFY": "justified",
        None: "left",
    }

    def load(self, path: Union[str, Path]) -> list[Block]:
        if DocxDocument is None:
            raise RuntimeError(
                "python-docx is not installed. Run: pip install python-docx"
            )

        doc = DocxDocument(str(path))
        blocks: list[Block] = []
        page_num = 1

        for para in doc.paragraphs:
            # Detect explicit page breaks in any run of this paragraph.
            if any(
                br.get(qn("w:type"), "") == "page"
                for run in para.runs
                for br in run._r.findall(qn("w:br"))
            ):
                page_num += 1

            text = para.text.strip()
            if not text:
                continue

            style_name: str = para.style.name if para.style else ""

            # ✅ FIX 5: Collect font properties from the FIRST run that has
            # a font size, rather than accumulating across multiple runs.
            # The original loop set bold/italic from early runs, then
            # overwrote them from later runs (whichever run finally had a
            # font_size), mixing properties from different runs unpredictably.
            # Example bug: run-1 bold=True/size=None, run-2 bold=False/size=12
            # → original result bold=False (wrong); fixed result bold=True.
            font_size = 0.0
            font_name = ""
            bold = False
            italic = False

            primary_run = None
            for run in para.runs:
                if run.font.size:
                    primary_run = run
                    break
            # Fall back to the first run if none carries an explicit size.
            if primary_run is None and para.runs:
                primary_run = para.runs[0]

            if primary_run is not None:
                font_size = primary_run.font.size.pt if primary_run.font.size else 0.0
                font_name = primary_run.font.name or ""
                bold    = bool(primary_run.bold)
                italic  = bool(primary_run.italic)

            # Fallback: read font size from paragraph style.
            if font_size == 0.0 and para.style and para.style.font.size:
                font_size = para.style.font.size.pt

            # Paragraph-level bold override via pPr/rPr/w:b.
            ppr = para._p.find(qn("w:pPr"))
            if ppr is not None:
                rpr = ppr.find(qn("w:rPr"))
                if rpr is not None and rpr.find(qn("w:b")) is not None:
                    bold = True

            # Left indent.
            indent_left = 0.0
            if para.paragraph_format.left_indent:
                try:
                    indent_left = para.paragraph_format.left_indent.pt
                except Exception:
                    pass

            # Alignment.
            align_raw = (
                str(para.alignment).split(".")[-1] if para.alignment else None
            )
            alignment = self._ALIGN_MAP.get(align_raw, "left")

            # TOC entry detection via style name.
            is_toc = "toc" in style_name.lower()

            blocks.append(Block(
                text=text,
                page=page_num,
                style=style_name,
                font_name=font_name,
                font_size=font_size,
                bold=bold,
                italic=italic,
                alignment=alignment,
                indent_left=indent_left,
                is_toc_entry=is_toc,
            ))

        return blocks
