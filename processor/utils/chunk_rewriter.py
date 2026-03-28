from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from core.logger import log
from indexing.chunking import Chunk
from utils.llm_chunk_rewriter import rewrite_chunk_with_llm
from utils.text_utils import split_into_sentences


_SKIP_SENTINEL = "[SKIP: Non-narrative content]"
_COMMON_ACRONYMS = {
    "SOP": "Standard Operating Procedure (SOP)",
    "CIP": "Cleaning-in-Place (CIP)",
    "BMR": "Batch Manufacturing Record (BMR)",
    "GMP": "Good Manufacturing Practices (GMP)",
    "QC": "Quality Control (QC)",
    "OQ": "Operational Qualification (OQ)",
    "WFI": "Water for Injection (WFI)",
}
_GENERIC_SECTION_TITLES = {
    "document_body",
    "body",
    "section",
    "content",
    "procedure",
    "document",
}
_EQUIPMENT_CODE_MAP = {
    "SSR": "Stainless Steel Reactor",
    "FER": "Fermenter Unit",
    "PRT": "Process Tank",
    "GLR": "Glass Lined Reactor",
    "JGR": "Jacketed Glass Reactor",
    "CLR": "Cold Room",
}
_LEADING_NUMBER_RE = re.compile(r"^\s*(?:\(?[a-zA-Z]\)|[•*●▪◦➢\-]+)?\s*(?:\d+(?:\.\d+)*[.)-]?\s*)?")
_TABLE_ROW_RE = re.compile(r"\|")
_FIGURE_RE = re.compile(r"^(?:figure|fig\.?|table)\s+\d+[:.\s-]", re.IGNORECASE)
_FORM_RE = re.compile(r"(?:sign\s*&?\s*date|checked\s+by|approved\s+by|yes/no|☐|___+)", re.IGNORECASE)
_TABLE_HEADER_RE = re.compile(
    r"(?i)(?:\bSI\.?\s*No\.?\b|\bTag\s*No\.?\b|\bDescription\b|\bDate\s*/\s*Time\b|\bCarried\s+out\s+by\b)"
)
_INLINE_NOISE_PATTERNS = [
    re.compile(r"(?i)\bSI\.?\s*No\.?\b"),
    re.compile(r"(?i)\bTag\s*No\.?\b"),
    re.compile(r"(?i)\bDescription\b"),
    re.compile(r"(?i)\bYes\s*/?\s*No\.?\b"),
    re.compile(r"(?i)\bDate\s*/\s*Time\b"),
    re.compile(r"(?i)\bStep\s+Carried\s+out\s+by\b"),
    re.compile(r"(?i)\bCarried\s+out\s+by\b"),
    re.compile(r"(?i)\bTrend\s+chart\s+attached\s*:?\s*Yes\s*/?\s*No\.?\b"),
    re.compile(r"(?i)\bAttachment\s+for\b"),
]
_REF_REPLACEMENTS = [
    (re.compile(r"\bas\s+per\s+step\s+\d+(?:\.\d+)+\b", re.IGNORECASE), "as per the previous step"),
    (re.compile(r"\bas\s+per\s+step\s*,?", re.IGNORECASE), "as per the previous step"),
    (re.compile(r"\bstep\s+\d+(?:\.\d+)+\b", re.IGNORECASE), "the previous step"),
    (re.compile(r"\bsection\s+\d+(?:\.\d+)+\b", re.IGNORECASE), "the relevant section"),
]
_IMPERATIVE_RE = re.compile(
    r"^(open|close|start|stop|record|verify|check|ensure|clean|rinse|dry|connect|disconnect|"
    r"add|adjust|maintain|allow|transfer|charge|collect|remove|wear|switch|operate|flush|"
    r"sterilize|inspect|review|document|monitor|use|keep|drain|wash|sanitize)\b",
    re.IGNORECASE,
)
_CODE_RE = re.compile(r"\b[A-Z]{1,4}\d?-[A-Z]{2,4}-\d{2,3}\b")
_VALVE_RE = re.compile(r"\b([A-Z]{1,3}V-\d{2,3}[A-Z]?)\b")


def _strip_numbering(text: str) -> str:
    cleaned = _LEADING_NUMBER_RE.sub("", text or "").strip()
    cleaned = re.sub(r"\b\d+(?:\.\d+)+(?=[A-Za-z])", "", cleaned)
    cleaned = re.sub(r"\b\d+(?:\.\d+)+\b", "", cleaned)
    cleaned = re.sub(r"^[.\-:)\s]+", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" :-")


def _clean_doc_title(doc_name: str) -> str:
    name = re.sub(r"\.[A-Za-z0-9]+$", "", (doc_name or "").strip())
    name = name.replace("_", " ")
    return re.sub(r"\s+", " ", name).strip()


def _clean_section_title(section_name: str, section_path: str = "", doc_name: str = "") -> str:
    raw_title = section_path or section_name or "this procedure"
    parts = [part.strip() for part in raw_title.split(">") if part.strip()]
    cleaned_parts: list[str] = []
    for part in parts:
        cleaned = _strip_numbering(part)
        if cleaned and cleaned not in cleaned_parts:
            cleaned_parts.append(cleaned)
    title = " - ".join(cleaned_parts) if cleaned_parts else ""
    if title.lower().replace(" ", "_") in _GENERIC_SECTION_TITLES:
        return _clean_doc_title(doc_name) or "this procedure"
    return title or _clean_doc_title(doc_name) or "this procedure"


def _looks_like_non_narrative(line: str) -> bool:
    text = line.strip()
    if not text:
        return True
    if _TABLE_ROW_RE.search(text):
        return True
    if "\t" in text:
        return True
    if _FIGURE_RE.match(text):
        return True
    if _FORM_RE.search(text):
        return True
    if _TABLE_HEADER_RE.search(text) and len(re.findall(_TABLE_HEADER_RE, text)) >= 2:
        return True
    if re.match(r"^(?:see\s+)?(?:figure|fig\.?|table)\s+\d+\b", text, re.IGNORECASE):
        return True
    if len(re.findall(r"\b[A-Z]{2,5}-\d{2,3}\b", text)) >= 2 and len(text.split()) <= 8:
        return True
    if len(re.findall(r"\b[A-Z0-9/-]+\b", text)) >= 4 and len(text.split()) <= 6:
        return True
    return False


def _clean_narrative_line(text: str) -> str:
    cleaned = text.strip()
    for pattern in _INLINE_NOISE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)

    cleaned = re.sub(r"(?i)\bopen\s*:\s*$", "open", cleaned)
    cleaned = re.sub(r"(?i)\bclosed\s*:\s*$", "closed", cleaned)
    cleaned = re.sub(r"\b[a-zA-Z]\.\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .:;-")

    # Drop lines that collapse to repeated header words after cleanup.
    if not cleaned:
        return ""
    if _TABLE_HEADER_RE.search(cleaned) and len(cleaned.split()) <= 6:
        return ""
    return cleaned


def _expand_acronyms(text: str) -> str:
    expanded = text
    for acronym, full_form in _COMMON_ACRONYMS.items():
        if acronym not in expanded:
            continue
        if full_form.lower() in expanded.lower():
            continue
        expanded = re.sub(rf"\b{acronym}\b", full_form, expanded, count=1)
    return expanded


def _expand_equipment_codes(text: str, section_title: str) -> str:
    def repl(match: re.Match[str]) -> str:
        code = match.group(0)
        middle = code.split("-")[1]
        descriptor = _EQUIPMENT_CODE_MAP.get(middle)
        title_lower = section_title.lower()
        if descriptor is None:
            if "fermenter" in title_lower:
                descriptor = "Fermenter Unit"
            elif "glass lined reactor" in title_lower:
                descriptor = "Glass Lined Reactor"
            elif "reactor" in title_lower:
                descriptor = "Reactor"
            elif "tank" in title_lower:
                descriptor = "Process Tank"
        if descriptor is None:
            return code
        return f"{descriptor} ({code})"

    return _CODE_RE.sub(repl, text)


def _expand_valve_tags(text: str) -> str:
    if not _VALVE_RE.search(text):
        return text
    return _VALVE_RE.sub(lambda m: f"valve {m.group(1)}", text)


def _normalize_references(text: str) -> str:
    updated = text
    for pattern, replacement in _REF_REPLACEMENTS:
        updated = pattern.sub(replacement, updated)
    updated = re.sub(r"\b(?:refer\s+to|see)\s+(?:the\s+)?(?:table|figure)\s+\d+\b", "", updated, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", updated).strip()


def _resolve_fragment(sentence: str, section_title: str) -> str:
    cleaned = sentence.strip()
    if not cleaned:
        return ""

    cleaned = re.sub(r"^(and|then|thereafter|followed by)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^(?:note|notes)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    if re.match(r"^(it|they|these)\b", cleaned, re.IGNORECASE):
        cleaned = re.sub(r"^it\b", section_title, cleaned, count=1, flags=re.IGNORECASE)
        cleaned = re.sub(r"^they\b", "The operators", cleaned, count=1, flags=re.IGNORECASE)
        cleaned = re.sub(r"^these\b", "These steps", cleaned, count=1, flags=re.IGNORECASE)
    if re.match(r"^to\s+\w+", cleaned, re.IGNORECASE):
        cleaned = f"The purpose is to {cleaned[3:].strip()}"

    if cleaned and cleaned[0].islower():
        if _IMPERATIVE_RE.match(cleaned):
            cleaned = f"The operator must {cleaned}"

    if _IMPERATIVE_RE.match(cleaned):
        return cleaned[0].upper() + cleaned[1:]
    return cleaned[0].upper() + cleaned[1:] if cleaned else cleaned


def rewrite_chunk_text(raw_text: str, section_name: str, section_path: str = "", doc_name: str = "") -> str:
    section_title = _clean_section_title(section_name, section_path, doc_name)
    raw_lines = [line.strip() for line in re.split(r"[\r\n]+", raw_text or "") if line.strip()]

    narrative_lines: list[str] = []
    for line in raw_lines:
        stripped = _strip_numbering(line)
        if not stripped:
            continue
        stripped = _normalize_references(stripped)
        stripped = _clean_narrative_line(stripped)
        if not stripped or _looks_like_non_narrative(stripped):
            continue
        stripped = _expand_acronyms(stripped)
        stripped = _expand_equipment_codes(stripped, section_title)
        stripped = _expand_valve_tags(stripped)
        if stripped:
            narrative_lines.append(stripped)

    if not narrative_lines:
        return _SKIP_SENTINEL

    sentences: list[str] = []
    for line in narrative_lines:
        for sentence in split_into_sentences(line):
            rebuilt = _resolve_fragment(sentence, section_title)
            if not rebuilt:
                continue
            if rebuilt.startswith("Warning:") or rebuilt.startswith("Caution:"):
                sentences.append(rebuilt.rstrip(".") + ".")
                continue
            sentences.append(rebuilt.rstrip(".") + ".")

    if not sentences:
        return _SKIP_SENTINEL

    body = " ".join(sentences)
    body = re.sub(r"\s+", " ", body).strip()
    if not body:
        return _SKIP_SENTINEL
    return f"Regarding {section_title}: {body}"


def rewrite_chunks_for_embedding(
    chunks: list[Chunk],
    mode: str = "llm",
    max_workers: int = 4,
    max_tokens: int = 700,
    timeout_seconds: int = 60,
) -> None:
    selected_mode = (mode or "llm").strip().lower()
    if not chunks:
        return

    if selected_mode == "off":
        for chunk in chunks:
            chunk.rewritten_text = chunk.raw_text or chunk.text
            chunk.text = chunk.rewritten_text
        return

    if selected_mode == "rule_based":
        for chunk in chunks:
            rewritten = rewrite_chunk_text(
                chunk.raw_text or chunk.text,
                chunk.section_name,
                chunk.section_path,
                chunk.doc_name,
            )
            chunk.rewritten_text = rewritten
            chunk.text = rewritten
        return

    log.info("Rewriting %d chunk(s) with LLM prompt (workers=%d) ...", len(chunks), max_workers)
    fallback_count = 0

    def _llm_or_fallback(chunk: Chunk) -> tuple[Chunk, str, bool]:
        raw_text = chunk.raw_text or chunk.text
        section_header = chunk.section_path or chunk.section_name
        doc_title = _clean_doc_title(chunk.doc_name)
        try:
            rewritten = rewrite_chunk_with_llm(
                raw_text,
                doc_title,
                section_header,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
            return chunk, rewritten, False
        except Exception as exc:
            log.warning("LLM chunk rewrite failed for %s (%s). Falling back to rule-based rewrite.", chunk.id, exc)
            rewritten = rewrite_chunk_text(raw_text, chunk.section_name, chunk.section_path, chunk.doc_name)
            return chunk, rewritten, True

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        futures = [executor.submit(_llm_or_fallback, chunk) for chunk in chunks]
        for future in as_completed(futures):
            chunk, rewritten, used_fallback = future.result()
            chunk.rewritten_text = rewritten
            chunk.text = rewritten
            fallback_count += int(used_fallback)

    if fallback_count:
        log.warning("%d chunk(s) used rule-based fallback after LLM rewrite failure.", fallback_count)
