"""Pipeline configuration via pydantic-settings.

All settings are overridable via environment variables prefixed `RAG_` or via a
`.env` file in the working directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Top-level pipeline configuration.

    Each section maps onto a pluggable component. Components read from this
    object rather than from os.environ directly so configuration is testable.
    """

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- Embedding ----
    embedder: Literal["sentence-transformers", "openai"] = "sentence-transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 64

    # ---- Vector store ----
    vector_store_path: Path = Path(".rag_index")
    collection_name: str = "rag_pipeline"

    # ---- Chunking ----
    chunking_strategy: Literal["fixed", "recursive", "semantic"] = "recursive"
    chunk_size: int = 512
    chunk_overlap: int = 64
    semantic_threshold: float = 0.75

    # ---- Retrieval ----
    top_k: int = 5
    candidate_k: int = 50  # first-stage candidates before rerank
    hybrid_dense_weight: float = 0.5
    hybrid_sparse_weight: float = 0.5
    rrf_k: int = 60  # standard RRF constant

    # ---- Reranking ----
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ---- Generation ----
    generator: Literal["openai", "anthropic"] = "openai"
    openai_chat_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-haiku-4-5-20251001"
    generation_max_tokens: int = 1024
    generation_temperature: float = 0.1

    # ---- API keys (optional; only needed for backends that use them) ----
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    # ---- Observability ----
    log_level: str = "INFO"
    log_json: bool = False
    cost_log_path: Path | None = None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide Settings instance.

    Cached so we don't re-parse env on every call. Tests can clear the cache
    via `get_settings.cache_clear()`.
    """
    return Settings()
