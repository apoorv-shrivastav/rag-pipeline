"""Eval runner.

Reads a JSONL test set, runs retrieval (and optionally generation) for each
question, computes per-query metrics, and prints an aggregated table.

Test set schema (one JSON object per line):
    {
        "question": "...",
        "relevant_sources": ["abs/path/to/file1.md", "abs/path/to/file2.md"],
        "ground_truth": "expected answer (optional, used for relevance signal)"
    }

We match retrieved chunks against `relevant_sources` by their `source` metadata
(file path). This is the most stable label format — chunk_ids change when you
re-chunk, but source paths don't.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from rag_pipeline.evaluation.generation_metrics import (
    answer_relevance,
    context_utilization,
    faithfulness,
)
from rag_pipeline.evaluation.retrieval_metrics import (
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from rag_pipeline.generation.generator import Generator
from rag_pipeline.observability.logger import get_logger
from rag_pipeline.retrieval.hybrid import HybridRetriever
from rag_pipeline.retrieval.reranker import CrossEncoderReranker

log = get_logger("evaluation.runner")


@dataclass
class PerQueryResult:
    question: str
    metrics: dict[str, float]
    answer: str | None = None
    retrieved_sources: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    per_query: list[PerQueryResult]
    aggregate: dict[str, float]

    def as_table_rows(self) -> list[tuple[str, float]]:
        return [(k, round(v, 4)) for k, v in self.aggregate.items()]


def _load_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _normalize_source(s: str) -> str:
    return str(Path(s).resolve())


class EvalRunner:
    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        generator: Generator | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.reranker = reranker

    def run(
        self,
        test_set: str | Path,
        *,
        top_k: int = 5,
        run_generation: bool = True,
    ) -> EvalReport:
        per_query: list[PerQueryResult] = []
        for row in _load_jsonl(Path(test_set)):
            per_query.append(self._eval_one(row, top_k=top_k, run_generation=run_generation))

        aggregate = self._aggregate(per_query)
        return EvalReport(per_query=per_query, aggregate=aggregate)

    def _eval_one(
        self, row: dict[str, Any], *, top_k: int, run_generation: bool
    ) -> PerQueryResult:
        question = row["question"]
        relevant = {_normalize_source(s) for s in row.get("relevant_sources", [])}
        ground_truth = row.get("ground_truth", "")

        retrieved = self.retriever.retrieve(question, top_k=max(top_k * 5, 25))
        if self.reranker is not None:
            retrieved = self.reranker.rerank(question, retrieved, top_k=top_k)
        else:
            retrieved = retrieved[:top_k]

        # Labels are at the document level (source path), but retrieval returns
        # chunks — multiple chunks can come from the same document. Dedupe
        # while preserving order so a single relevant doc isn't counted twice
        # and NDCG/precision can't exceed 1.0.
        retrieved_sources_raw = [
            _normalize_source(c.metadata.get("source", "")) for c in retrieved
        ]
        seen: set[str] = set()
        retrieved_sources: list[str] = []
        for src in retrieved_sources_raw:
            if src in seen:
                continue
            seen.add(src)
            retrieved_sources.append(src)

        metrics: dict[str, float] = {
            f"precision@{top_k}": precision_at_k(retrieved_sources, relevant, top_k),
            f"recall@{top_k}": recall_at_k(retrieved_sources, relevant, top_k),
            "mrr": mean_reciprocal_rank(retrieved_sources, relevant),
            f"ndcg@{top_k}": ndcg_at_k(retrieved_sources, relevant, top_k),
        }

        answer: str | None = None
        if run_generation and self.generator is not None:
            try:
                gen = self.generator.generate(question, retrieved)
                answer = gen.answer
                contexts = [c.text for c in retrieved]
                metrics["faithfulness"] = faithfulness(answer, contexts)
                metrics["context_utilization"] = context_utilization(answer, contexts)
                metrics["answer_relevance"] = answer_relevance(
                    answer, ground_truth or question
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("generation_failed", extra={"q": question, "err": str(exc)})

        return PerQueryResult(
            question=question,
            metrics=metrics,
            answer=answer,
            retrieved_sources=retrieved_sources,
        )

    @staticmethod
    def _aggregate(results: list[PerQueryResult]) -> dict[str, float]:
        if not results:
            return {}
        keys: set[str] = set()
        for r in results:
            keys.update(r.metrics.keys())
        agg: dict[str, float] = {}
        for k in sorted(keys):
            vals = [r.metrics[k] for r in results if k in r.metrics]
            if vals:
                agg[k] = sum(vals) / len(vals)
        return agg
