"""Output guardrails.

We focus on a *grounding check* — the most useful guardrail in RAG. For each
sentence in the answer, we measure lexical overlap (token Jaccard) with the
retrieved context. Sentences below a threshold are flagged as "unsupported,"
which is the lightest-weight hallucination signal that catches the most
common failure mode: the model padding answers with confident-sounding
sentences that aren't in the context.

This is intentionally not an LLM-judge. Cheap, deterministic, fast.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "if", "then", "of", "in", "on", "at", "to", "for",
    "by", "with", "from", "as", "this", "that", "these", "those", "it",
    "its", "their", "there", "here", "we", "you", "i", "he", "she", "they",
    "do", "does", "did", "have", "has", "had", "not", "no", "yes",
}


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if t.lower() not in _STOP and len(t) > 2}


@dataclass
class SentenceCheck:
    sentence: str
    overlap: float
    supported: bool


@dataclass
class GuardrailReport:
    overall_grounded: bool
    grounding_score: float  # mean overlap across sentences, 0..1
    sentence_checks: list[SentenceCheck] = field(default_factory=list)
    unsupported_sentences: list[str] = field(default_factory=list)


def check_grounding(
    answer: str,
    contexts: Sequence[str],
    *,
    threshold: float = 0.15,
) -> GuardrailReport:
    """Check whether each sentence of `answer` is supported by `contexts`.

    `threshold` is the minimum token-Jaccard overlap a sentence must have with
    the union of contexts to be considered grounded. The default of 0.15 was
    picked empirically — strict enough to catch obvious hallucinations,
    loose enough to tolerate paraphrase.
    """
    if not answer.strip():
        return GuardrailReport(overall_grounded=False, grounding_score=0.0)

    context_tokens: set[str] = set()
    for c in contexts:
        context_tokens |= _tokens(c)

    sentences = [s.strip() for s in _SENTENCE_RE.split(answer) if s.strip()]
    if not sentences:
        sentences = [answer.strip()]

    checks: list[SentenceCheck] = []
    for sent in sentences:
        st = _tokens(sent)
        if not st:
            checks.append(SentenceCheck(sentence=sent, overlap=1.0, supported=True))
            continue
        overlap = len(st & context_tokens) / len(st)
        checks.append(
            SentenceCheck(sentence=sent, overlap=overlap, supported=overlap >= threshold)
        )

    score = sum(c.overlap for c in checks) / len(checks)
    unsupported = [c.sentence for c in checks if not c.supported]
    return GuardrailReport(
        overall_grounded=not unsupported,
        grounding_score=round(score, 3),
        sentence_checks=checks,
        unsupported_sentences=unsupported,
    )
