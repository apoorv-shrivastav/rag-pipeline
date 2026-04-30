"""Tests for retrieval and generation metrics."""

from __future__ import annotations

import math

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


def test_precision_at_k():
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 2) == 0.5
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, 4) == 0.5
    assert precision_at_k([], {"a"}, 5) == 0.0
    assert precision_at_k(["a"], {"a"}, 1) == 1.0


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 3) == 1.0
    assert recall_at_k(["a", "b"], {"a", "c"}, 2) == 0.5
    assert recall_at_k(["x"], set(), 5) == 0.0


def test_mrr_returns_zero_when_no_relevant_retrieved():
    assert mean_reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_mrr_first_position_is_one():
    assert mean_reciprocal_rank(["a", "b"], {"a"}) == 1.0


def test_mrr_third_position_is_one_third():
    assert mean_reciprocal_rank(["x", "y", "a"], {"a"}) == 1 / 3


def test_ndcg_perfect_ranking_is_one():
    val = ndcg_at_k(["a", "b", "c"], {"a", "b", "c"}, 3)
    assert math.isclose(val, 1.0)


def test_ndcg_worst_ranking_is_smaller_than_perfect():
    perfect = ndcg_at_k(["a", "b", "c", "d"], {"a", "b"}, 4)
    bad = ndcg_at_k(["c", "d", "a", "b"], {"a", "b"}, 4)
    assert bad < perfect


def test_ndcg_zero_when_nothing_relevant_retrieved():
    assert ndcg_at_k(["x", "y"], {"a", "b"}, 2) == 0.0


def test_faithfulness_high_when_answer_is_in_context():
    answer = "Acme offers a 30-day refund window from the date of purchase."
    contexts = ["Acme offers a 30-day refund window from the date of purchase. Email support to start one."]
    score = faithfulness(answer, contexts)
    assert score > 0.5


def test_faithfulness_low_when_answer_unrelated_to_context():
    answer = "Pluto is the smallest planet in the solar system."
    contexts = ["Acme offers a 30-day refund window."]
    score = faithfulness(answer, contexts)
    assert score < 0.2


def test_answer_relevance_penalizes_off_topic():
    on = answer_relevance(
        "Acme refunds within 30 days of purchase.",
        "What is Acme's refund window?",
    )
    off = answer_relevance(
        "Bananas grow in tropical climates.",
        "What is Acme's refund window?",
    )
    assert on > off


def test_context_utilization_zero_for_no_chunks():
    assert context_utilization("any answer", []) == 0.0
