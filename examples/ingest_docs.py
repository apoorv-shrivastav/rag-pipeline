"""Ingest the sample_docs/ folder into a local index.

Run from the project root:

    python examples/ingest_docs.py
"""

from __future__ import annotations

from pathlib import Path

from rag_pipeline.config import get_settings
from rag_pipeline.embeddings.base import build_embedder
from rag_pipeline.ingest.pipeline import IngestPipeline
from rag_pipeline.retrieval.bm25 import BM25Index
from rag_pipeline.retrieval.vector_store import ChromaVectorStore


def main() -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    vstore = ChromaVectorStore(
        path=settings.vector_store_path, collection_name=settings.collection_name
    )
    bm25 = BM25Index(persist_path=Path(settings.vector_store_path) / "bm25.jsonl")
    pipeline = IngestPipeline(embedder=embedder, vector_store=vstore, bm25_index=bm25)

    sample_docs = Path(__file__).resolve().parent.parent / "sample_docs"
    result = pipeline.run(sample_docs, chunking_strategy="recursive", chunk_size=512, overlap=64)
    print(f"Ingested {result.documents_loaded} docs → {result.chunks_written} chunks")


if __name__ == "__main__":
    main()
