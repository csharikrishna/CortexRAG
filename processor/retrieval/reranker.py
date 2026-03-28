"""
retrieval/reranker.py
======================
Cross-encoder reranker using BAAI/bge-reranker-base.
Scores every (query, passage) pair jointly for precision.
Falls back to original order gracefully if model unavailable.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from core.config import RetrievalSettings
from core.logger import log

if TYPE_CHECKING:
    from retrieval.engine import ResultChunk


class CrossEncoderReranker:

    def __init__(self, settings: RetrievalSettings):
        self.settings = settings
        self._model = None
        self._mode: str = "none"
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, settings.reranker_executor_workers),
            thread_name_prefix="reranker",
        )

    def _load(self):
        if self._model is not None:
            return
        log.info("Loading reranker: %s", self.settings.reranker_model)
        try:
            from FlagEmbedding import FlagReranker
            self._model = FlagReranker(
                self.settings.reranker_model,
                use_fp16=False,
            )
            self._mode = "flag"
        except ImportError:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(
                    self.settings.reranker_model,
                    device=self.settings.embedding_device,
                    max_length=384,
                )
                self._mode = "sentence_transformers"
            except Exception as exc:
                log.warning("Reranker unavailable: %s. Skipping rerank.", exc)
                self._mode = "none"

    async def rerank(
        self,
        query: str,
        chunks: list["ResultChunk"],
        top_k: int,
    ) -> list["ResultChunk"]:
        if not chunks:
            return chunks
        loop = asyncio.get_running_loop()
        try:
            scores: list[float] = await loop.run_in_executor(
                self._executor,
                lambda: self._score(query, [c.text for c in chunks]),
            )
        except Exception as exc:
            log.warning("Reranker failed: %s — returning RRF order", exc)
            return chunks[:top_k]

        for chunk, score in zip(chunks, scores):
            chunk.score = float(score)

        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks[:top_k]

    def _score(self, query: str, passages: list[str]) -> list[float]:
        self._load()
        if self._mode == "none":
            return [1.0] * len(passages)

        pairs = [[query, p[:1024]] for p in passages]

        if self._mode == "flag":
            raw = self._model.compute_score(pairs, normalize=True)
            return list(raw) if hasattr(raw, "__iter__") else [float(raw)]
        else:
            raw = self._model.predict(pairs, batch_size=32, show_progress_bar=False)
            scores = 1.0 / (1.0 + np.exp(-np.array(raw)))
            return scores.tolist()
