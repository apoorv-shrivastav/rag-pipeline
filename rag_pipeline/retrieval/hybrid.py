"""Hybrid retrieval = dense + sparse merged by Reciprocal Rank Fusion.

RRF score for an item is sum over rankers of `weight / (k + rank)`. It is
parameter-light, robust to scale differences between rankers, and consistently
beats raw score averaging when the underlying scores aren't comparable
(cosine similarity vs BM25). See Cormack et al. 2009.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_pipeline.config import Settings, get_settings
from rag_pipeline.embeddings.base import Embedder
from rag_pipeline.observability.logger import get_logger
from rag_pipeline.retrieval.bm25 import BM25Index
from rag_pipeline.retrieval.vector_store import VectorStore

log = get_logger("retrieval.hybrid")


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None
    debug: dict[str, Any] = field(default_factory=dict)


def reciprocal_rank_fusion(
    dense: list[tuple[str, int]],
    sparse: list[tuple[str, int]],
    *,
    dense_weight: float,
    sparse_weight: float,
    k: int = 60,
) -> dict[str, float]:
    """Return a {chunk_id: rrf_score} mapping from two ranked lists.

    Each input is a list of (chunk_id, rank) where rank is 1-indexed.
    """
    scores: dict[str, float] = {}
    for chunk_id, rank in dense:
        scores[chunk_id] = scores.get(chunk_id, 0.0) + dense_weight / (k + rank)
    for chunk_id, rank in sparse:
        scores[chunk_id] = scores.get(chunk_id, 0.0) + sparse_weight / (k + rank)
    return scores


class HybridRetriever:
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

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        s = self.settings
        ck = candidate_k or s.candidate_k
        tk = top_k or s.top_k

        q_vec = self.embedder.embed_one(query)
        dense_hits = self.vector_store.query(q_vec, top_k=ck)
        sparse_hits = self.bm25_index.query(query, top_k=ck)

        dense_ranked = [(h.chunk_id, i + 1) for i, h in enumerate(dense_hits)]
        sparse_ranked = [(h.chunk_id, i + 1) for i, h in enumerate(sparse_hits)]

        rrf = reciprocal_rank_fusion(
            dense_ranked,
            sparse_ranked,
            dense_weight=s.hybrid_dense_weight,
            sparse_weight=s.hybrid_sparse_weight,
            k=s.rrf_k,
        )

        # Build a unified pool keyed by chunk_id, preferring dense data when present.
        pool: dict[str, RetrievedChunk] = {}
        for i, h in enumerate(dense_hits):
            pool[h.chunk_id] = RetrievedChunk(
                chunk_id=h.chunk_id,
                text=h.text,
                metadata=h.metadata,
                score=rrf.get(h.chunk_id, 0.0),
                dense_rank=i + 1,
                debug={"dense_score": h.score},
            )
        for i, h in enumerate(sparse_hits):
            existing = pool.get(h.chunk_id)
            if existing is not None:
                existing.sparse_rank = i + 1
                existing.debug["bm25_score"] = h.score
            else:
                pool[h.chunk_id] = RetrievedChunk(
                    chunk_id=h.chunk_id,
                    text=h.text,
                    metadata=h.metadata,
                    score=rrf.get(h.chunk_id, 0.0),
                    sparse_rank=i + 1,
                    debug={"bm25_score": h.score},
                )

        ranked = sorted(pool.values(), key=lambda r: r.score, reverse=True)
        return ranked[:tk]
