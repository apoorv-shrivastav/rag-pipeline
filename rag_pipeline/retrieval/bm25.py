"""BM25 sparse index.

BM25 ranks by lexical overlap and TF-IDF-like statistics. We persist the
corpus (id + text + metadata) as JSONL alongside the vector store so the
sparse index can be rebuilt deterministically from disk.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from rag_pipeline.ingest.chunker import Chunk
from rag_pipeline.observability.logger import get_logger

log = get_logger("retrieval.bm25")

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class BM25Hit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float


class BM25Index:
    """In-memory BM25 over chunk text, with on-disk JSONL persistence."""

    def __init__(self, *, persist_path: str | Path) -> None:
        self.persist_path = Path(persist_path)
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []
        self._bm25 = None
        self._load()

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        with self.persist_path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    self._records.append(json.loads(line))
        self._rebuild()

    def _rebuild(self) -> None:
        from rank_bm25 import BM25Okapi

        if not self._records:
            self._bm25 = None
            return
        corpus = [_tokenize(r["text"]) for r in self._records]
        self._bm25 = BM25Okapi(corpus)

    def add(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        # Dedupe by chunk_id so re-ingest is idempotent.
        existing = {r["chunk_id"] for r in self._records}
        new_records: list[dict[str, Any]] = []
        for c in chunks:
            if c.chunk_id in existing:
                continue
            new_records.append(
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "metadata": {
                        "source": c.source,
                        "chunk_index": c.chunk_index,
                        "char_start": c.char_start,
                        "char_end": c.char_end,
                        **({"section": c.section} if c.section else {}),
                        **{
                            k: v
                            for k, v in c.metadata.items()
                            if isinstance(v, (str, int, float, bool)) or v is None
                        },
                    },
                }
            )
        if not new_records:
            return
        self._records.extend(new_records)
        with self.persist_path.open("a") as f:
            for r in new_records:
                f.write(json.dumps(r) + "\n")
        self._rebuild()

    def query(self, query: str, top_k: int) -> list[BM25Hit]:
        if not self._bm25 or not self._records:
            return []
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        # A document is a candidate iff at least one query token actually appears
        # in it — checking score sign is unreliable (BM25 IDF is negative on tiny
        # corpora). Tokenize each candidate's text and intersect.
        query_set = set(query_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        out: list[BM25Hit] = []
        for idx, score in ranked:
            if len(out) >= top_k:
                break
            r = self._records[idx]
            doc_tokens = set(_tokenize(r["text"]))
            if not (query_set & doc_tokens):
                continue
            out.append(
                BM25Hit(
                    chunk_id=r["chunk_id"],
                    text=r["text"],
                    metadata=r["metadata"],
                    score=float(score),
                )
            )
        return out

    def count(self) -> int:
        return len(self._records)

    def reset(self) -> None:
        self._records = []
        self._bm25 = None
        if self.persist_path.exists():
            self.persist_path.unlink()
