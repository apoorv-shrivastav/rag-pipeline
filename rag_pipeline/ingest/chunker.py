"""Chunking strategies.

Three strategies are provided, all returning the same `Chunk` shape so they
are interchangeable downstream:

- `FixedSizeChunker` — simple sliding window over characters with overlap.
- `RecursiveChunker` — splits by progressively finer separators (paragraph →
  sentence → word) until each piece fits the size budget. Mirrors the
  approach popularised by LangChain's RecursiveCharacterTextSplitter, which
  is a strong default for most prose.
- `SemanticChunker` — splits by sentence then merges adjacent sentences whose
  embeddings remain similar; emits a new chunk when similarity drops below a
  threshold. Captures topic shifts inside long-form text.

Every chunk carries provenance metadata: source path, chunk index, char span,
and section header (if a heading was found above it).
"""

from __future__ import annotations

import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

from rag_pipeline.ingest.loader import Document
from rag_pipeline.ingest.preprocessor import (
    clean_text,
    extract_headings,
    heading_for_offset,
)


@dataclass
class Chunk:
    """A unit of retrievable text with provenance.

    `chunk_id` is stable for a given (source, index, text) so re-ingesting the
    same document produces the same id and ChromaDB upserts cleanly.
    """

    text: str
    source: str
    chunk_index: int
    char_start: int
    char_end: int
    section: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self) -> None:
        if not self.chunk_id:
            ns = uuid.NAMESPACE_URL
            self.chunk_id = str(uuid.uuid5(ns, f"{self.source}::{self.chunk_index}"))


class Chunker(ABC):
    """Abstract chunking interface."""

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Split a document into a list of chunks."""

    def chunk_many(self, documents: Sequence[Document]) -> list[Chunk]:
        out: list[Chunk] = []
        for doc in documents:
            out.extend(self.chunk(doc))
        return out


# ---------- Fixed-size ----------


class FixedSizeChunker(Chunker):
    def __init__(self, chunk_size: int = 512, overlap: int = 64) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[Chunk]:
        text = clean_text(document.text)
        headings = extract_headings(text)
        chunks: list[Chunk] = []
        step = self.chunk_size - self.overlap
        idx = 0
        for start in range(0, len(text), step):
            end = min(start + self.chunk_size, len(text))
            piece = text[start:end].strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    source=document.source,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                    section=heading_for_offset(headings, start),
                    metadata={"strategy": "fixed", **document.metadata},
                )
            )
            idx += 1
            if end == len(text):
                break
        return chunks


# ---------- Recursive ----------


class RecursiveChunker(Chunker):
    """Recursive split by descending separators until pieces fit chunk_size.

    Default separators try semantic boundaries first (double-newline = paragraph)
    then progressively finer ones. Pieces that still exceed the budget after the
    finest separator fall back to a hard character slice.
    """

    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 64,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = list(separators)

    def chunk(self, document: Document) -> list[Chunk]:
        text = clean_text(document.text)
        headings = extract_headings(text)
        # We split into (text, char_offset) pairs so chunk metadata stays accurate.
        pieces = self._split(text, 0, self.separators)
        merged = self._merge(pieces)
        return [
            Chunk(
                text=piece_text,
                source=document.source,
                chunk_index=i,
                char_start=offset,
                char_end=offset + len(piece_text),
                section=heading_for_offset(headings, offset),
                metadata={"strategy": "recursive", **document.metadata},
            )
            for i, (piece_text, offset) in enumerate(merged)
        ]

    def _split(
        self, text: str, base_offset: int, separators: list[str]
    ) -> list[tuple[str, int]]:
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [(text, base_offset)]
        if not separators:
            # All separators exhausted; hard-slice to honour the size budget.
            return [
                (text[s : s + self.chunk_size], base_offset + s)
                for s in range(0, len(text), self.chunk_size)
            ]
        sep, *rest = separators
        out: list[tuple[str, int]] = []
        # Walk the text, tracking offset so we can keep accurate char spans.
        cursor = 0
        for match in re.finditer(re.escape(sep), text):
            piece = text[cursor : match.end()]
            if piece:
                if len(piece) > self.chunk_size:
                    out.extend(self._split(piece, base_offset + cursor, rest))
                else:
                    out.append((piece, base_offset + cursor))
            cursor = match.end()
        tail = text[cursor:]
        if tail:
            if len(tail) > self.chunk_size:
                out.extend(self._split(tail, base_offset + cursor, rest))
            else:
                out.append((tail, base_offset + cursor))
        # If no separator matched at all, fall through to the next finer one.
        if not out and text:
            return self._split(text, base_offset, rest)
        return out

    def _merge(self, pieces: list[tuple[str, int]]) -> list[tuple[str, int]]:
        """Greedy merge of small pieces up to chunk_size, with overlap between chunks."""
        out: list[tuple[str, int]] = []
        buffer = ""
        buffer_offset: int | None = None
        for piece_text, offset in pieces:
            if buffer_offset is None:
                buffer = piece_text
                buffer_offset = offset
                continue
            if len(buffer) + len(piece_text) <= self.chunk_size:
                buffer += piece_text
            else:
                out.append((buffer.strip(), buffer_offset))
                # Carry overlap from tail of previous buffer
                if self.overlap > 0 and len(buffer) > self.overlap:
                    tail = buffer[-self.overlap :]
                    buffer = tail + piece_text
                    buffer_offset = offset - len(tail)
                else:
                    buffer = piece_text
                    buffer_offset = offset
        if buffer.strip():
            assert buffer_offset is not None
            out.append((buffer.strip(), buffer_offset))
        return out


# ---------- Semantic ----------


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


class SemanticChunker(Chunker):
    """Group adjacent sentences whose embeddings stay above a similarity threshold.

    Useful when chunk *coherence* matters more than uniform size. The embedder
    is injected so we don't recreate one on every call. If you don't have an
    embedder available at chunk time, fall back to the recursive chunker.
    """

    def __init__(
        self,
        embedder,  # rag_pipeline.embeddings.base.Embedder
        max_chunk_size: int = 1024,
        threshold: float = 0.75,
    ) -> None:
        self.embedder = embedder
        self.max_chunk_size = max_chunk_size
        self.threshold = threshold

    def chunk(self, document: Document) -> list[Chunk]:
        text = clean_text(document.text)
        headings = extract_headings(text)
        sentences = self._split_sentences(text)
        if not sentences:
            return []

        sentence_texts = [s for s, _ in sentences]
        embeddings = self.embedder.embed(sentence_texts)
        sims = _cosine_consecutive(embeddings)

        chunks: list[Chunk] = []
        cur_text = sentences[0][0]
        cur_offset = sentences[0][1]
        idx = 0

        for i in range(1, len(sentences)):
            sent_text, sent_offset = sentences[i]
            sim = sims[i - 1]
            would_overflow = len(cur_text) + len(sent_text) + 1 > self.max_chunk_size
            if sim < self.threshold or would_overflow:
                chunks.append(
                    Chunk(
                        text=cur_text.strip(),
                        source=document.source,
                        chunk_index=idx,
                        char_start=cur_offset,
                        char_end=cur_offset + len(cur_text),
                        section=heading_for_offset(headings, cur_offset),
                        metadata={"strategy": "semantic", **document.metadata},
                    )
                )
                idx += 1
                cur_text = sent_text
                cur_offset = sent_offset
            else:
                cur_text = f"{cur_text} {sent_text}"

        chunks.append(
            Chunk(
                text=cur_text.strip(),
                source=document.source,
                chunk_index=idx,
                char_start=cur_offset,
                char_end=cur_offset + len(cur_text),
                section=heading_for_offset(headings, cur_offset),
                metadata={"strategy": "semantic", **document.metadata},
            )
        )
        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[tuple[str, int]]:
        """Return (sentence, offset) pairs."""
        out: list[tuple[str, int]] = []
        cursor = 0
        for part in _SENTENCE_SPLIT_RE.split(text):
            part = part.strip()
            if not part:
                continue
            offset = text.find(part, cursor)
            if offset == -1:
                offset = cursor
            out.append((part, offset))
            cursor = offset + len(part)
        return out


def _cosine_consecutive(vecs: list[list[float]]) -> list[float]:
    """Cosine similarity between vecs[i] and vecs[i+1]."""
    import math

    sims: list[float] = []
    for i in range(len(vecs) - 1):
        a, b = vecs[i], vecs[i + 1]
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(x * x for x in b))
        sims.append(dot / (na * nb) if na and nb else 0.0)
    return sims


def build_chunker(
    strategy: str,
    *,
    chunk_size: int,
    overlap: int,
    embedder=None,
    semantic_threshold: float = 0.75,
) -> Chunker:
    """Factory: map a strategy name to a configured Chunker instance."""
    if strategy == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
    if strategy == "semantic":
        if embedder is None:
            raise ValueError("semantic chunker requires an embedder")
        return SemanticChunker(
            embedder=embedder, max_chunk_size=chunk_size * 2, threshold=semantic_threshold
        )
    raise ValueError(f"unknown chunking strategy: {strategy}")
