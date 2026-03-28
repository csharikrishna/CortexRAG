from __future__ import annotations

import os

import httpx

from core.logger import log


_SYSTEM_PROMPT = """
You are a pharmaceutical SOP engineer and technical editor. Your goal is to transform messy, noisy OCR/PDF text chunks into clean, semantically rich, and structured text suitable for a high-precision RAG system.

### GUIDELINES:
1.  **Strict Accuracy**: Never hallucinate or add new information. Only clean and reformat what is provided.
2.  **Context preservation**: Ensure equipment codes, batch numbers, and chemical units are preserved exactly.
3.  **Narrative Flow**: Convert bulleted fragments into coherent technical sentences if they represent a single procedural step.
4.  **No Structural Noise**: Remove page numbers, header/footer repetitions, and metadata markers.
5.  **Output Format**: Return ONLY the cleaned text. No preamble or meta-commentary.
"""

_PROMPT_TEMPLATE = """
### INPUT DOCUMENT CHUNK:
{raw_chunk_text}

### INSTRUCTIONS:
Clean and rewrite the above pharmaceutical manufacturing document chunk. 
- Expand common acronyms where appropriate (e.g., SOP, BMR, GMP).
- Ensure equipment tags and valve codes are clearly associated with their actions.
- Remove noisy headers, footers, and structural PDF artifacts.
- Maintain the technical rigor required for regulatory compliance.

Cleaned Segment:
"""


def build_chunk_rewrite_prompt(raw_chunk_text: str, document_title: str, section_header: str) -> str:
    return _PROMPT_TEMPLATE.format(
        raw_chunk_text=(raw_chunk_text or "").strip(),
        document_title=(document_title or "").strip(),
        section_header=(section_header or "").strip(),
    )


def _call_llm(system: str, prompt: str, max_tokens: int, timeout_seconds: int) -> str:
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    ollama_url = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3")
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    groq_model = os.getenv("GROQ_MODEL", "mixtral-8x7b-32768")

    with httpx.Client(timeout=float(timeout_seconds)) as http:
        if provider == "groq":
            if not groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not set")
            resp = http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {groq_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": groq_model,
                    "max_tokens": max_tokens,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

        # Default Ollama
        resp = http.post(
            f"{ollama_url}/api/chat",
            json={
                "model": ollama_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def rewrite_chunk_with_llm(
    raw_chunk_text: str,
    document_title: str,
    section_header: str,
    max_tokens: int = 700,
    timeout_seconds: int = 60,
) -> str:
    prompt = build_chunk_rewrite_prompt(raw_chunk_text, document_title, section_header)
    result = _call_llm(_SYSTEM_PROMPT, prompt, max_tokens, timeout_seconds).strip()
    result = result.strip().strip("`").strip()
    if result.lower().startswith("rewritten text:"):
        result = result.split(":", 1)[1].strip()
    if not result:
        raise RuntimeError("LLM chunk rewrite returned empty text")
    log.debug("LLM chunk rewrite complete for section '%s'", section_header or document_title)
    return result
