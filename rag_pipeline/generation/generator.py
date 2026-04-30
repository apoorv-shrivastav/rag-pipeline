"""LLM generation wrapper.

Supports OpenAI and Anthropic via a uniform `generate()` method. The
generator owns the cost tracker, the prompt builder, and the post-generation
guardrail check — so callers get a single object that yields a complete,
attributed, grounded answer in one call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from rag_pipeline.config import Settings, get_settings
from rag_pipeline.generation.guardrails import GuardrailReport, check_grounding
from rag_pipeline.generation.prompts import build_messages, format_context
from rag_pipeline.observability.cost_tracker import CostTracker
from rag_pipeline.observability.logger import get_logger
from rag_pipeline.retrieval.hybrid import RetrievedChunk

log = get_logger("generation.generator")


@dataclass
class GenerationResult:
    answer: str
    sources: list[dict[str, Any]]
    guardrail: GuardrailReport
    model: str
    usage: dict[str, int] = field(default_factory=dict)


class Generator:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.cost_tracker = cost_tracker

    def generate(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
        *,
        run_guardrails: bool = True,
    ) -> GenerationResult:
        s = self.settings
        ctx = format_context(chunks)
        messages = build_messages(question, chunks)

        if not chunks:
            answer = "I don't have any context to answer that question."
            return GenerationResult(
                answer=answer,
                sources=[],
                guardrail=check_grounding(answer, []),
                model=self._active_model(),
                usage={},
            )

        if s.generator == "openai":
            answer, usage, model = self._call_openai(messages)
        elif s.generator == "anthropic":
            answer, usage, model = self._call_anthropic(messages)
        else:  # pragma: no cover
            raise ValueError(f"unknown generator: {s.generator}")

        guardrail = (
            check_grounding(answer, [c.text for c in chunks])
            if run_guardrails
            else GuardrailReport(overall_grounded=True, grounding_score=1.0)
        )
        return GenerationResult(
            answer=answer, sources=ctx.sources, guardrail=guardrail, model=model, usage=usage
        )

    def _active_model(self) -> str:
        s = self.settings
        return s.openai_chat_model if s.generator == "openai" else s.anthropic_model

    # ---- Backends ----

    def _call_openai(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, int], str]:
        from openai import OpenAI

        s = self.settings
        client = OpenAI(api_key=s.openai_api_key) if s.openai_api_key else OpenAI()
        resp = client.chat.completions.create(
            model=s.openai_chat_model,
            messages=messages,
            temperature=s.generation_temperature,
            max_tokens=s.generation_max_tokens,
        )
        answer = resp.choices[0].message.content or ""
        u = resp.usage
        usage = {
            "prompt_tokens": getattr(u, "prompt_tokens", 0),
            "completion_tokens": getattr(u, "completion_tokens", 0),
            "total_tokens": getattr(u, "total_tokens", 0),
        }
        if self.cost_tracker is not None:
            self.cost_tracker.record(
                s.openai_chat_model,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
            )
        return answer, usage, s.openai_chat_model

    def _call_anthropic(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, dict[str, int], str]:
        from anthropic import Anthropic

        s = self.settings
        client = Anthropic(api_key=s.anthropic_api_key) if s.anthropic_api_key else Anthropic()
        # Anthropic separates system from messages.
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        chat = [m for m in messages if m["role"] != "system"]
        resp = client.messages.create(
            model=s.anthropic_model,
            system=system,
            messages=chat,
            max_tokens=s.generation_max_tokens,
            temperature=s.generation_temperature,
        )
        # `content` is a list of blocks; the typical case is a single text block.
        answer = "".join(getattr(b, "text", "") for b in resp.content)
        usage = {
            "prompt_tokens": getattr(resp.usage, "input_tokens", 0),
            "completion_tokens": getattr(resp.usage, "output_tokens", 0),
            "total_tokens": (
                getattr(resp.usage, "input_tokens", 0)
                + getattr(resp.usage, "output_tokens", 0)
            ),
        }
        if self.cost_tracker is not None:
            self.cost_tracker.record(
                s.anthropic_model,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
            )
        return answer, usage, s.anthropic_model
