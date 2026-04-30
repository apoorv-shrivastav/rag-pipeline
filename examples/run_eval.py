"""Run the bundled evaluation set against the local index.

Run after `examples/ingest_docs.py`:

    python examples/run_eval.py
"""

from __future__ import annotations

from pathlib import Path

from rag_pipeline.config import get_settings
from rag_pipeline.embeddings.base import build_embedder
from rag_pipeline.evaluation.eval_runner import EvalRunner
from rag_pipeline.generation.generator import Generator
from rag_pipeline.retrieval.bm25 import BM25Index
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.retrieval.reranker import CrossEncoderReranker
from rag_pipeline.retrieval.vector_store import ChromaVectorStore


def main() -> None:
    settings = get_settings()
    embedder = build_embedder(settings)
    vstore = ChromaVectorStore(
        path=settings.vector_store_path, collection_name=settings.collection_name
    )
    bm25 = BM25Index(persist_path=Path(settings.vector_store_path) / "bm25.jsonl")
    retriever = HybridRetriever(embedder=embedder, vector_store=vstore, bm25_index=bm25)
    reranker = CrossEncoderReranker(model=settings.reranker_model)
    generator = Generator(settings=settings)

    runner = EvalRunner(retriever=retriever, generator=generator, reranker=reranker)
    test_set = Path(__file__).resolve().parent.parent / "rag_pipeline" / "evaluation" / "test_sets" / "sample_qa.jsonl"
    report = runner.run(test_set, top_k=settings.top_k, run_generation=True)

    print(f"Eval over {len(report.per_query)} queries:")
    for k, v in report.aggregate.items():
        print(f"  {k:25s} {v:.4f}")


if __name__ == "__main__":
    main()
