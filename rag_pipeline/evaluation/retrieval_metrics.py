"""Retrieval metrics.

All metrics take:
- `retrieved`: ordered list of identifiers (chunk_id or source path) returned
  by the retriever, best-first.
- `relevant`: set of identifiers that are *truly* relevant per the labels.

We support per-query computation; aggregate across a test set with
arithmetic mean (the runner does this).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the top-k retrieved that are relevant."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    rel = set(relevant)
    return sum(1 for r in top if r in rel) / k


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant items found in the top-k."""
    rel = set(relevant)
    if not rel:
        return 0.0
    top = set(retrieved[:k])
    return len(top & rel) / len(rel)


def mean_reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant item (1-indexed); 0 if none retrieved."""
    rel = set(relevant)
    for i, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k.

    We treat relevance as binary (item is or isn't in the relevant set).
    Gain is 1 for relevant items; the discount at position i is 1/log2(i+1).
    The ideal ranking puts all relevant items first.
    """
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0
    dcg = 0.0
    for i, r in enumerate(retrieved[:k], start=1):
        if r in rel:
            dcg += 1.0 / math.log2(i + 1)
    ideal_n = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg > 0 else 0.0
