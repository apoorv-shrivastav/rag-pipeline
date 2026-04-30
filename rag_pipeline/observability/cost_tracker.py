"""Token & cost accounting.

Pricing is intentionally simple — a flat USD-per-1M-tokens table per model.
You should keep `_PRICING` updated to match your provider's published rates.
Unknown models cost zero (so the tracker still records token counts).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock


@dataclass
class TokenUsage:
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    embedding_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.embedding_tokens


# USD per 1M tokens. (input, output) for chat models; single value for embeddings.
_PRICING: dict[str, tuple[float, float]] = {
    # Chat
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-opus-4-7": (15.00, 75.00),
    # Embeddings — second value unused
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


def _cost_for(model: str, usage: TokenUsage) -> float:
    rate = _PRICING.get(model)
    if rate is None:
        return 0.0
    in_rate, out_rate = rate
    return (
        (usage.prompt_tokens + usage.embedding_tokens) * in_rate / 1_000_000
        + usage.completion_tokens * out_rate / 1_000_000
    )


@dataclass
class CostTracker:
    """Thread-safe accumulator for token usage and dollar cost across a run."""

    entries: list[TokenUsage] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    def record(
        self,
        model: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        embedding_tokens: int = 0,
    ) -> TokenUsage:
        usage = TokenUsage(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            embedding_tokens=embedding_tokens,
        )
        with self._lock:
            self.entries.append(usage)
        return usage

    @property
    def total_tokens(self) -> int:
        return sum(e.total_tokens for e in self.entries)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(_cost_for(e.model, e) for e in self.entries), 6)

    def summary(self) -> dict[str, object]:
        per_model: dict[str, dict[str, int | float]] = {}
        for e in self.entries:
            row = per_model.setdefault(
                e.model,
                {"prompt_tokens": 0, "completion_tokens": 0, "embedding_tokens": 0, "cost_usd": 0.0},
            )
            row["prompt_tokens"] += e.prompt_tokens
            row["completion_tokens"] += e.completion_tokens
            row["embedding_tokens"] += e.embedding_tokens
            row["cost_usd"] = round(row["cost_usd"] + _cost_for(e.model, e), 6)
        return {
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "per_model": per_model,
        }
