"""Generation metrics.

We deliberately keep these reference-free *or* very cheap to compute. They
are not a substitute for human eval — they're a smoke detector that flags
regressions when you change retrieval/prompts.

- `faithfulness`: same idea as the runtime guardrail — share of answer
  sentences supported by the retrieved context.
- `answer_relevance`: token-overlap between answer and question (after
  removing stopwords). Low score means the model went off-topic.
- `context_utilization`: share of retrieved chunks whose tokens overlap
  meaningfully with the answer. Low score means most retrieved context was
  unused — your retriever is over-fetching.
"""

from __future__ import annotations

import re
from typing import Sequence

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "if", "then", "of", "in", "on", "at", "to", "for",
    "by", "with", "from", "as", "this", "that", "these", "those", "it",
    "its", "their", "there", "here", "we", "you", "i", "he", "she", "they",
    "do", "does", "did", "have", "has", "had", "not", "no", "yes",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
}


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP and len(t) > 2}


def faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Share of answer sentences supported by context (token Jaccard ≥ 0.15)."""
    from rag_pipeline.generation.guardrails import check_grounding

    report = check_grounding(answer, contexts)
    return report.grounding_score


def answer_relevance(answer: str, question: str) -> float:
    """Token overlap between answer and question, normalized by question size."""
    qt, at = _tokens(question), _tokens(answer)
    if not qt:
        return 0.0
    return len(qt & at) / len(qt)


def context_utilization(answer: str, contexts: Sequence[str]) -> float:
    """Fraction of retrieved chunks whose tokens overlap with the answer."""
    if not contexts:
        return 0.0
    at = _tokens(answer)
    if not at:
        return 0.0
    used = 0
    for c in contexts:
        ct = _tokens(c)
        if not ct:
            continue
        if len(at & ct) / max(len(ct), 1) >= 0.05:
            used += 1
    return used / len(contexts)
