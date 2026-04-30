"""Run a single query against the local index, with reranking + generation.

Run after `examples/ingest_docs.py`:

    python examples/query.py "What is Acme's refund window?"
"""

from __future__ import annotations

import sys
from pathlib import Path

from rag_pipeline.config import get_settings
from rag_pipeline.embeddings.base import build_embedder
from rag_pipeline.generation.generator import Generator
from rag_pipeline.observability.cost_tracker import CostTracker
from rag_pipeline.retrieval.bm25 import BM25Index
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.retrieval.reranker import CrossEncoderReranker
from rag_pipeline.retrieval.vector_store import ChromaVectorStore


def main(question: str) -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    vstore = ChromaVectorStore(
        path=settings.vector_store_path, collection_name=settings.collection_name
    )
    bm25 = BM25Index(persist_path=Path(settings.vector_store_path) / "bm25.jsonl")
    retriever = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)
    reranker = CrossEncoderReranker(model=settings.reranker_model)

    candidates = retriever.retrieve(question, top_k=25)
    top = reranker.rerank(question, candidates, top_k=settings.top_k)

    cost = CostTracker()
    gen = Generator(settings=settings, cost_tracker=cost)
    result = gen.generate(question, top)

    print("Answer:")
    print(result.answer)
    print()
    print("Sources:")
    for s in result.sources:
        print(f"  [{s['number']}] {s['source']}")
    print()
    print(f"Grounded: {result.guardrail.overall_grounded} (score={result.guardrail.grounding_score})")
    print(f"Cost: ${cost.total_cost_usd:.6f}  ({cost.total_tokens} tokens)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python examples/query.py 'your question here'")
        raise SystemExit(2)
    main(" ".join(sys.argv[1:]))
