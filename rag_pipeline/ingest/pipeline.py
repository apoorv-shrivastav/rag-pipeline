"""Ingest orchestration: load → chunk → embed → write to vector store + BM25 index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rag_pipeline.config import Settings, get_settings
from rag_pipeline.ingest.chunker import Chunk, build_chunker
from rag_pipeline.ingest.loader import load_path
from rag_pipeline.observability.logger import get_logger
from rag_pipeline.observability.traces import Trace

if TYPE_CHECKING:
    from rag_pipeline.embeddings.base import Embedder
    from rag_pipeline.retrieval.bm25 import BM25Index
    from rag_pipeline.retrieval.vector_store import VectorStore

log = get_logger("ingest.pipeline")


@dataclass
class IngestResult:
    documents_loaded: int
    chunks_written: int
    trace: Trace


class IngestPipeline:
    """Orchestrate one ingest run.

    Components are injected so this class is trivially testable. Callers
    typically construct one via the CLI factory in `cli.py`.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        settings: Settings | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.settings = settings or get_settings()

    def run(
        self,
        path: str | Path,
        *,
        chunking_strategy: str | None = None,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> IngestResult:
        s = self.settings
        strategy = chunking_strategy or s.chunking_strategy
        size = chunk_size or s.chunk_size
        olap = overlap if overlap is not None else s.chunk_overlap
        chunker = build_chunker(
            strategy,
            chunk_size=size,
            overlap=olap,
            embedder=self.embedder if strategy == "semantic" else None,
            semantic_threshold=s.semantic_threshold,
        )

        trace = Trace()
        with trace.span("load", path=str(path)) as sp:
            documents = list(load_path(path))
            sp.set(documents=len(documents))

        with trace.span("chunk", strategy=strategy, size=size, overlap=olap) as sp:
            chunks: list[Chunk] = chunker.chunk_many(documents)
            sp.set(chunks=len(chunks))

        if not chunks:
            log.warning("no_chunks_produced", extra={"path": str(path)})
            return IngestResult(documents_loaded=len(documents), chunks_written=0, trace=trace)

        with trace.span("embed", model=getattr(self.embedder, "model_name", "?")) as sp:
            texts = [c.text for c in chunks]
            vectors = self.embedder.embed(texts)
            sp.set(vectors=len(vectors), dim=len(vectors[0]) if vectors else 0)

        with trace.span("write_vector_store") as sp:
            self.vector_store.add(chunks=chunks, embeddings=vectors)
            sp.set(written=len(chunks))

        with trace.span("write_bm25") as sp:
            self.bm25_index.add(chunks)
            sp.set(written=len(chunks))

        log.info(
            "ingest_complete",
            extra={
                "documents": len(documents),
                "chunks": len(chunks),
                "trace": trace.to_dict(),
            },
        )
        return IngestResult(
            documents_loaded=len(documents),
            chunks_written=len(chunks),
            trace=trace,
        )
