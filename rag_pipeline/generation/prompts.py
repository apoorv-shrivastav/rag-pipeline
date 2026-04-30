"""Prompt templates with explicit source attribution.

We number each context chunk and instruct the model to cite the numbers it
relies on. Inline citations make it cheap to surface sources in the UI and
make the guardrail check possible (we know which chunks the model claims to
have used).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rag_pipeline.retrieval.hybrid import RetrievedChunk

SYSTEM_PROMPT = (
    "You are a careful research assistant. Answer the user's question using ONLY the "
    "provided context. If the context does not contain the answer, say so explicitly. "
    "Cite the source numbers you used in square brackets like [1], [2]. Do not invent "
    "facts that are not in the context."
)


@dataclass
class FormattedContext:
    text: str  # the rendered context block ready to drop into a prompt
    sources: list[dict[str, str | int | None]]  # [{number, source, section, chunk_id}]


def format_context(chunks: Sequence[RetrievedChunk]) -> FormattedContext:
    lines: list[str] = []
    sources: list[dict[str, str | int | None]] = []
    for i, c in enumerate(chunks, start=1):
        section = c.metadata.get("section")
        src = c.metadata.get("source", "?")
        header = f"[{i}] {src}"
        if section:
            header += f" — {section}"
        lines.append(f"{header}\n{c.text}")
        sources.append(
            {
                "number": i,
                "source": str(src),
                "section": section if isinstance(section, str) else None,
                "chunk_id": c.chunk_id,
            }
        )
    return FormattedContext(text="\n\n---\n\n".join(lines), sources=sources)


def build_messages(question: str, chunks: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
    """Return a list of chat messages ready for OpenAI/Anthropic."""
    ctx = format_context(chunks)
    user = (
        f"Context:\n{ctx.text}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above. Cite source numbers in [brackets]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
