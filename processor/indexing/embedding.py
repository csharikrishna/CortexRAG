from __future__ import annotations

from typing import List
import torch
from sentence_transformers import SentenceTransformer

from core.logger import log
from indexing.chunking import Chunk
from utils.chunk_rewriter import rewrite_chunks_for_embedding
from utils.text_utils import normalize_text_for_embedding


_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def _get_device() -> str:
    """Return CUDA if available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_embedding_model(model_name: str) -> SentenceTransformer:
    """Load and cache a sentence-transformer model."""
    if model_name not in _MODEL_CACHE:
        device = _get_device()
        log.info("Loading embedding model '%s' on %s", model_name, device)

        try:
            _MODEL_CACHE[model_name] = SentenceTransformer(
                model_name,
                device=device,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model '{model_name}': {e}"
            ) from e

    return _MODEL_CACHE[model_name]


def embed_chunks(
    chunks: List[Chunk],
    model_name: str,
    batch_size: int = 64,
    rewrite_mode: str = "llm",
    rewrite_workers: int = 4,
    rewrite_max_tokens: int = 700,
    rewrite_timeout_seconds: int = 60,
) -> None:
    """Generate embeddings for chunk objects in-place."""
    if not chunks:
        return

    rewrite_chunks_for_embedding(
        chunks,
        mode=rewrite_mode,
        max_workers=rewrite_workers,
        max_tokens=rewrite_max_tokens,
        timeout_seconds=rewrite_timeout_seconds,
    )
    model = get_embedding_model(model_name)

    texts = [normalize_text_for_embedding(c.text) for c in chunks]
    for chunk, normalized_text in zip(chunks, texts):
        chunk.normalized_text = normalized_text

    valid_indices = [i for i, t in enumerate(texts) if t.strip()]
    skipped_count = len(chunks) - len(valid_indices)

    if not valid_indices:
        log.warning("No valid text to embed across %d chunk(s).", len(chunks))
        return

    if skipped_count:
        log.warning("%d chunk(s) skipped due to empty normalized text.", skipped_count)

    log.info(
        "Computing embeddings for %d/%d chunk(s) (batch_size=%d)",
        len(valid_indices),
        len(chunks),
        batch_size,
    )

    valid_texts = [texts[i] for i in valid_indices]

    try:
        embeddings = model.encode(
            valid_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
    except Exception as e:
        log.error("Embedding failed for model '%s': %s", model_name, e)
        return

    for idx, emb in zip(valid_indices, embeddings):
        chunks[idx].embedding = emb

    log.info(
        "Embeddings computed: %d assigned, %d skipped",
        len(valid_indices),
        skipped_count,
    )
