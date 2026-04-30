"""OpenAI embeddings backend."""

from __future__ import annotations

from typing import Sequence

from rag_pipeline.embeddings.base import Embedder
from rag_pipeline.observability.cost_tracker import CostTracker
from rag_pipeline.observability.logger import get_logger

log = get_logger("embeddings.openai")

_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder(Embedder):
    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        batch_size: int = 64,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        from openai import OpenAI

        self.model_name = model
        self.dim = _DIMS.get(model, 1536)
        self.batch_size = batch_size
        self._client = OpenAI(api_key=api_key) if api_key else OpenAI()
        self.cost_tracker = cost_tracker

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            resp = self._client.embeddings.create(model=self.model_name, input=batch)
            out.extend([d.embedding for d in resp.data])
            if self.cost_tracker is not None:
                tokens = getattr(resp.usage, "total_tokens", 0) or sum(len(t) // 4 for t in batch)
                self.cost_tracker.record(self.model_name, embedding_tokens=tokens)
        return out
