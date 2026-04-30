"""Tests for the RRF fusion logic.

These tests are pure functions over rank lists — no embedder, vector store,
or LLM is required.
"""

from __future__ import annotations

from rag_pipeline.retrieval.hybrid import reciprocal_rank_fusion


def test_rrf_combines_two_lists():
    dense = [("a", 1), ("b", 2), ("c", 3)]
    sparse = [("b", 1), ("a", 2), ("d", 3)]
    scores = reciprocal_rank_fusion(
        dense, sparse, dense_weight=1.0, sparse_weight=1.0, k=60
    )
    # 'a' and 'b' appear in both lists; both should outrank 'c' and 'd'.
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_two = {ranked[0][0], ranked[1][0]}
    assert top_two == {"a", "b"}


def test_rrf_weight_biases_toward_dense():
    dense = [("a", 1)]
    sparse = [("b", 1)]
    scores = reciprocal_rank_fusion(
        dense, sparse, dense_weight=10.0, sparse_weight=1.0, k=60
    )
    assert scores["a"] > scores["b"]


def test_rrf_weight_biases_toward_sparse():
    dense = [("a", 1)]
    sparse = [("b", 1)]
    scores = reciprocal_rank_fusion(
        dense, sparse, dense_weight=1.0, sparse_weight=10.0, k=60
    )
    assert scores["b"] > scores["a"]


def test_rrf_higher_rank_lower_score():
    """An item at rank 1 must score higher than the same item at rank 5."""
    a_top = reciprocal_rank_fusion(
        [("a", 1)], [], dense_weight=1.0, sparse_weight=0.0
    )["a"]
    a_low = reciprocal_rank_fusion(
        [("a", 5)], [], dense_weight=1.0, sparse_weight=0.0
    )["a"]
    assert a_top > a_low


def test_rrf_empty_inputs_return_empty():
    assert reciprocal_rank_fusion([], [], dense_weight=1.0, sparse_weight=1.0) == {}
