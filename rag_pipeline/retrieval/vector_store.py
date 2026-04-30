"""Vector store interface plus a ChromaDB implementation.

ChromaDB is the default because it's an embedded, file-backed store — zero
infra, persists to a local path. The `VectorStore` Protocol means you can
swap to FAISS/pgvector/Qdrant by writing a single adapter without touching
upstream code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from rag_pipeline.ingest.chunker import Chunk
from rag_pipeline.observability.logger import get_logger

log = get_logger("retrieval.vector_store")


@dataclass
class VectorHit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float  # higher is better; we convert from distance internally


class VectorStore(Protocol):
    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None: ...
    def query(self, embedding: list[float], top_k: int) -> list[VectorHit]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


class ChromaVectorStore:
    """ChromaDB-backed vector store with local persistence."""

    def __init__(self, *, path: str | Path, collection_name: str = "rag_pipeline") -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.path),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self.collection_name = collection_name
        # We bring our own embeddings, so embedding_function=None is fine.
        self._coll = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None:
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [self._meta_for(c) for c in chunks]
        # upsert so re-ingesting same content is idempotent
        self._coll.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=list(embeddings))

    @staticmethod
    def _meta_for(c: Chunk) -> dict[str, Any]:
        m: dict[str, Any] = {
            "source": c.source,
            "chunk_index": c.chunk_index,
            "char_start": c.char_start,
            "char_end": c.char_end,
        }
        if c.section:
            m["section"] = c.section
        # Chroma metadata values must be primitives — flatten safely.
        for k, v in c.metadata.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                m[k] = v
        return m

    def query(self, embedding: list[float], top_k: int) -> list[VectorHit]:
        res = self._coll.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[VectorHit] = []
        for i, _id in enumerate(ids):
            # ChromaDB cosine distance is in [0, 2]; convert to similarity in [-1, 1]
            score = 1.0 - float(dists[i])
            out.append(
                VectorHit(
                    chunk_id=_id,
                    text=docs[i],
                    metadata=metas[i] or {},
                    score=score,
                )
            )
        return out

    def count(self) -> int:
        return int(self._coll.count())

    def reset(self) -> None:
        self._client.delete_collection(self.collection_name)
        self._coll = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )

    def all_chunks(self) -> list[VectorHit]:
        """Return every chunk in the store. Used to seed BM25 from persisted data."""
        res = self._coll.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        return [
            VectorHit(chunk_id=ids[i], text=docs[i], metadata=metas[i] or {}, score=0.0)
            for i in range(len(ids))
        ]
