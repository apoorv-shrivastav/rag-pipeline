"""Evaluation: retrieval and generation metrics, plus a runner."""

from rag_pipeline.evaluation.eval_runner import EvalRunner, EvalReport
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

__all__ = [
    "EvalReport",
    "EvalRunner",
    "answer_relevance",
    "context_utilization",
    "faithfulness",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]
