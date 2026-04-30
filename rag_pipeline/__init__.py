"""rag-pipeline: production-shaped RAG with hybrid retrieval, reranking, and evaluation."""

__version__ = "0.1.0"

from rag_pipeline.config import Settings, get_settings

__all__ = ["Settings", "get_settings", "__version__"]
