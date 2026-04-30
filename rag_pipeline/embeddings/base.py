"""Embedding interface.

Concrete backends (`OpenAIEmbedder`, `SentenceTransformerEmbedder`) live in
sibling modules. The base class fixes the call shape so retrieval and ingest
can stay agnostic to the choice.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence


class Embedder(ABC):
    """Abstract embedding backend."""

    model_name: str = "?"
    dim: int = 0

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts. Must preserve input order."""

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


def build_embedder(settings=None):
    """Construct an Embedder from a Settings object (defaults to global)."""
    from rag_pipeline.config import get_settings

    s = settings or get_settings()
    if s.embedder == "openai":
        from rag_pipeline.embeddings.openai_embedder import OpenAIEmbedder

        return OpenAIEmbedder(
            model=s.openai_embedding_model,
            api_key=s.openai_api_key,
            batch_size=s.embedding_batch_size,
        )
    if s.embedder == "sentence-transformers":
        from rag_pipeline.embeddings.sentence_transformer import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(
            model=s.embedding_model, batch_size=s.embedding_batch_size
        )
    raise ValueError(f"unknown embedder: {s.embedder}")
