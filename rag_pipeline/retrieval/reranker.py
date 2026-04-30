"""Cross-encoder reranking.

A cross-encoder scores (query, candidate) pairs jointly — slower per pair than
a bi-encoder but materially more precise. We rerank the top-K candidates from
hybrid retrieval and return them in the new order.
"""

from __future__ import annotations

from typing import Sequence

from rag_pipeline.observability.logger import get_logger
from rag_pipeline.retrieval.hybrid import RetrievedChunk

log = get_logger("retrieval.reranker")


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model
        self._model = CrossEncoder(model)

    def rerank(
        self, query: str, candidates: Sequence[RetrievedChunk], *, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [[query, c.text] for c in candidates]
        scores = self._model.predict(pairs).tolist()
        for c, s in zip(candidates, scores):
            c.rerank_score = float(s)
        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
        return ranked[: top_k or len(ranked)]
