"""Lightweight trace/span model.

We do not depend on OpenTelemetry — the goal here is a self-contained,
serializable record of every stage in a query lifecycle. If you later want OTel,
adapt `Span.to_dict()` into a span exporter.
"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class Span:
    name: str
    span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: float = field(default_factory=time.monotonic)
    ended_at: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        return round((self.ended_at - self.started_at) * 1000, 3)

    def end(self) -> None:
        self.ended_at = time.monotonic()

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "span_id": self.span_id,
            "duration_ms": self.duration_ms,
            "attributes": self.attributes,
        }


@dataclass
class Trace:
    """A trace is a flat ordered list of spans for a single pipeline run.

    Flat (rather than tree-structured) because the RAG pipeline stages are
    largely sequential — chunk → embed → retrieve → rerank → generate. If you
    later need parent/child, add a `parent_id` field to Span.
    """

    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        s = Span(name=name, attributes=dict(attrs))
        self.spans.append(s)
        try:
            yield s
        finally:
            s.end()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "spans": [s.to_dict() for s in self.spans],
            "total_ms": round(sum((s.duration_ms or 0) for s in self.spans), 3),
        }
