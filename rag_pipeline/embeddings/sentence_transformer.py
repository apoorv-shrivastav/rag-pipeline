"""Local sentence-transformers backend.

Default model `all-MiniLM-L6-v2` produces 384-dim vectors and runs on CPU.
First call will download the model on demand.
"""

from __future__ import annotations

from typing import Sequence

from rag_pipeline.embeddings.base import Embedder
from rag_pipeline.observability.logger import get_logger

log = get_logger("embeddings.st")


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, *, model: str = "all-MiniLM-L6-v2", batch_size: int = 64) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.batch_size = batch_size
        self._model = SentenceTransformer(model)
        # `get_embedding_dimension` is the post-2.5 name; fall back for older versions.
        getter = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(getter())

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
