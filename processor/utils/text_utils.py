"""
text_utils.py
=============
Shared text processing utilities for document chunking and embedding.

Extracted from build_index_and_similarity_report.py to eliminate duplication
and provide a single source of truth for text normalisation, filtering,
and section detection logic.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ─────────────────────────────────────────────────────────────────────────────
# SECTION NAME FILTER
# ─────────────────────────────────────────────────────────────────────────────


_SKIP_KEYWORDS = {
    "header", "footer", "cover", "cover_page", "title_page",
    "document_info", "doc_info", "doc_header", "metadata",
    "revision", "revision_history", "change_log", "changelog",
    "approval", "approvals", "sign_off", "signoff", "signature",
    "distribution", "document_control", "control",
    "toc", "table_of_contents", "contents", "index",
    "list_of_figures", "list_of_tables", "figures", "tables",
    "abbreviations", "acronyms", "glossary",
    "references", "bibliography", "citations", "guidelines", "hyperlinks",
    "appendix", "appendices", "annex", "annexure",
    "disclaimer", "legal", "copyright", "licence", "license",
    "acknowledgement", "acknowledgment", "foreword", "preface",
    "version", "change_history", "supersedes", "veeva",
    "rinse_before_use", "cleaning_checklist",
}


def is_body_section_name(sec_name: str) -> bool:
    """Return True if the section name belongs to document body content."""
    key = sec_name.lower().strip().replace(" ", "_").replace("-", "_")
    for kw in _SKIP_KEYWORDS:
        if kw in key:
            return False
    return True


def is_skip_heading(text: str) -> bool:
    """Return True if a heading text matches non-content skip patterns."""
    key = text.lower().strip().replace(" ", "_").replace("-", "_")
    key = re.sub(r"^\d+(_\d+)*_?", "", key).strip("_")
    for kw in _SKIP_KEYWORDS:
        if kw in key:
            return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# LINE-LEVEL FILTER
# ─────────────────────────────────────────────────────────────────────────────


def is_body_line(line: str) -> bool:
    """Return True if a line contains meaningful body content."""
    ln = line.strip()
    if not ln:
        return False
    if re.search(r"\.{3,}\s*\d+\s*$", ln):
        return False
    if re.match(r"^\d+$", ln):
        return False
    if re.match(r"^\.\d+\s*$", ln):
        return False
    if re.match(r"^page\s+\d+(\s+of\s+\d+)?$", ln, re.IGNORECASE):
        return False
    if re.match(r"^table\s+of\s+contents$", ln, re.IGNORECASE):
        return False
    if re.match(r"^table\s*[:\.]", ln, re.IGNORECASE):
        return False
    if re.match(r"^[\W\d\s]+$", ln):
        return False
    if re.match(r"^\d+(\.\d+)+\.?\s*$", ln):
        return False
    if re.match(r"^\d+(\.\d+)+\s+\S.*$", ln) and len(ln.split()) < 5:
        return False
    if re.match(r"^[A-Z]{2,5}\s*,", ln):
        return False
    if re.match(r"^(version|newly\s+introduced|this\s+supersedes|supersedes)",
                ln, re.IGNORECASE):
        return False
    tokens = ln.split()
    if all(re.match(r"^[A-Z]{1,5}$", t) for t in tokens) and len(tokens) <= 4:
        return False
    if len(tokens) < 5:
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# SENTENCE & PARAGRAPH SPLITTING
# ─────────────────────────────────────────────────────────────────────────────


_ABBREVIATIONS = (
    r"\b(e\.g|i\.e|vs|dr|mr|mrs|ms|prof|st|no|fig|sec|approx"
    r"|dept|govt|inc|ltd|etc)\."
)


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences, protecting common abbreviations."""
    protected = re.sub(
        _ABBREVIATIONS,
        lambda m: m.group().replace(".", "<!DOT!>"),
        text,
        flags=re.IGNORECASE,
    )
    raw = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\"])', protected)
    sentences = []
    for s in raw:
        s = s.replace("<!DOT!>", ".").strip()
        if s:
            sentences.append(s)
    return sentences if sentences else [text.strip()]


def split_into_paragraphs(text: str) -> list[str]:
    """Split text on double-newline boundaries."""
    parts = re.split(r"\n\s*\n+", text)
    return [p.strip() for p in parts if p.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# TEXT NORMALISATION — for embedding
# ─────────────────────────────────────────────────────────────────────────────


def normalize_text_for_embedding(text: str) -> str:
    """
    Normalize rewritten chunk text for embedding while preserving SOP meaning.

    This is intentionally conservative:
    - preserves equipment tags/codes exactly
    - preserves acronyms and original case
    - preserves conditional logic markers
    - preserves values with nearby units
    - removes only minimal filler / fragment noise
    """
    if not text:
        return ""

    raw_lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip()]
    if not raw_lines:
        return ""

    good_lines = []
    for ln in raw_lines:
        if re.match(r"^(?:figure|fig\.?|table)\s+\d+[:.\s-]", ln, re.IGNORECASE):
            continue
        if re.search(r"(?:sign\s*&?\s*date|yes/no|☐|___+)", ln, re.IGNORECASE):
            continue
        good_lines.append(ln)

    if not good_lines:
        return ""

    text = " ".join(good_lines)
    text = re.sub(r"\s+", " ", text).strip()

    # Keep codes intact while removing standalone section numbering noise.
    text = re.sub(r"(?<![A-Za-z0-9-])\d+(?:\.\d+)+(?![A-Za-z0-9-])", "", text)
    text = re.sub(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{2,4}\b", "", text)
    text = re.sub(r"\bv\d+(\.\d+)*\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\brev\s*\d+\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()

    minimal_stopwords = {"a", "an", "the"}
    logic_markers = {
        "if", "unless", "only", "where", "applicable",
        "fail", "pass", "alert", "warning",
    }
    action_verbs = {
        "flush", "sterilize", "calibrate", "pressurize", "drain",
        "verify", "check", "arrest", "clean", "rinse", "sanitize",
        "start", "stop", "open", "close", "collect", "record",
        "inspect", "operate", "maintain", "transfer",
    }

    code_re = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)+$")
    acronym_re = re.compile(r"^[A-Z]{2,}$")
    value_unit_re = re.compile(
        r"^\d+(?:\.\d+)?(?:kg|g|mg|mcg|ml|l|bar|mbar|psi|rpm|%|°C|°F|C|F)?$",
        re.IGNORECASE,
    )

    sentences = split_into_sentences(text)
    normalized_sentences: list[str] = []

    for sentence in sentences:
        sentence = re.sub(r"^(?:and\s+then|and|then)\s+", "", sentence.strip(), flags=re.IGNORECASE)
        sentence = re.sub(r"^In this section,\s*", "", sentence, flags=re.IGNORECASE)
        sentence = re.sub(r"\s+", " ", sentence).strip()
        if not sentence:
            continue

        tokens = re.findall(r"[A-Za-z0-9°%/-]+|[.,;:()]", sentence)
        kept_tokens: list[str] = []

        for token in tokens:
            if re.fullmatch(r"[.,;:()]", token):
                kept_tokens.append(token)
                continue

            lower = token.lower()
            if code_re.match(token) or acronym_re.match(token) or value_unit_re.match(token):
                kept_tokens.append(token)
                continue
            if lower in logic_markers or lower in action_verbs:
                kept_tokens.append(token)
                continue
            if lower in minimal_stopwords:
                continue
            kept_tokens.append(token)

        rebuilt = " ".join(kept_tokens)
        rebuilt = re.sub(r"\s+([.,;:)])", r"\1", rebuilt)
        rebuilt = re.sub(r"([(])\s+", r"\1", rebuilt)
        rebuilt = re.sub(r"\s+", " ", rebuilt).strip()
        if rebuilt:
            normalized_sentences.append(rebuilt)

    normalized_text = " ".join(normalized_sentences)
    normalized_text = re.sub(r"\s+", " ", normalized_text).strip()
    return normalized_text


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY CLEANING — for reports
# ─────────────────────────────────────────────────────────────────────────────


def clean_text_for_display(text: str) -> str:
    """Clean raw chunk text for Excel/report display."""
    if not text:
        return ""
    lines = re.split(r"[\r\n]+", text)
    clean_lines = []
    for line in lines:
        ln = line.strip()
        if not ln:
            continue
        if re.match(r"^table\s*[:\.]", ln, re.IGNORECASE):
            continue
        if re.match(r"^[A-Z]{2,5}\s*,", ln):
            continue
        if re.match(r"^(version|newly\s+introduced|this\s+supersedes)",
                    ln, re.IGNORECASE):
            continue
        ln = re.sub(r"^\.\d+\s*", "", ln)
        ln = re.sub(r"^\d+(\.\d+)*\.?\s+", "", ln)
        ln = re.sub(r"\b\d+(\.\d+)+\b", "", ln)
        ln = re.sub(r"\b\d{1,4}[-/]\d{1,2}[-/]\d{2,4}\b", "", ln)
        ln = re.sub(r"\b\d+\b", "", ln)
        ln = re.sub(r"\b[A-Z]{2,5}\s*,\s*[\w\s]+\.?", " ", ln)
        ln = re.sub(r"\b[A-Z]{2,}[-][A-Z0-9\-]+\b", "", ln)
        ln = re.sub(r"\bv\d+(\.\d+)*\b", "", ln, flags=re.IGNORECASE)
        ln = re.sub(r"\brev\s*\d+\b", "", ln, flags=re.IGNORECASE)
        ln = re.sub(r"\b[A-Z]{1,4}(?:\s+[A-Z]{1,4})+\b", "", ln)
        ln = re.sub(r"\b[A-Z]{1,4}\b(?=\s|$)", "", ln)
        ln = re.sub(r"[-/\\|]{1,3}", "", ln)
        ln = re.sub(r"[^a-zA-Z0-9\s.,;:()\-']", " ", ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        words       = [w for w in ln.split() if len(w) > 1]
        alpha_words = [w for w in words if re.match(r"^[a-zA-Z]{3,}$", w)]
        if len(words) < 4 or len(alpha_words) < 3:
            continue
        clean_lines.append(ln)
    return " ".join(clean_lines).strip()


# ─────────────────────────────────────────────────────────────────────────────
# AUTO SECTION DETECTION — template-free fallback
# ─────────────────────────────────────────────────────────────────────────────


def is_heading_block(block) -> bool:
    """Heuristically detect if a block is a section heading."""
    text = block.text.strip()
    if not text:
        return False
    words = text.split()
    style = getattr(block, "style", "") or ""
    if "heading" in style.lower():
        return True
    if re.match(r"^\d+(\.\d+)*\.?\s+[A-Z]", text) and len(words) <= 10:
        return True
    bold = getattr(block, "bold", False)
    if bold and len(words) <= 10 and not re.search(r"[.!?]$", text):
        return True
    if text == text.upper() and len(words) <= 8 and re.search(r"[A-Z]", text):
        return True
    return False


def extract_heading_name(text: str) -> str:
    """Extract the heading name, stripping leading section numbers."""
    cleaned = re.sub(r"^\d+(\.\d+)*\.?\s*", "", text.strip())
    return cleaned.strip() or text.strip()


def auto_detect_sections(blocks) -> list[tuple[str, int, list]]:
    """
    Auto-detect sections from blocks when no template is available.
    Returns list of (section_name, first_page, block_list).
    """
    sections:       list[tuple[str, int, list]] = []
    current_name  = "preamble"
    current_page  = blocks[0].page if blocks else 0
    current_blocks: list = []

    for block in blocks:
        if is_heading_block(block):
            if current_blocks:
                sections.append((current_name, current_page, current_blocks))
            current_name   = extract_heading_name(block.text)
            current_page   = block.page
            current_blocks = []
        else:
            current_blocks.append(block)

    if current_blocks:
        sections.append((current_name, current_page, current_blocks))

    return sections
