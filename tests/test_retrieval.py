"""Tests for the BM25 sparse index.

Vector store and full hybrid pipeline aren't tested here because they require
an embedding model. RRF logic is unit-tested in test_hybrid.py.
"""

from __future__ import annotations

from pathlib import Path

from rag_pipeline.ingest.chunker import Chunk
from rag_pipeline.retrieval.bm25 import BM25Index


def _chunk(idx: int, text: str, source: str = "/tmp/doc.md") -> Chunk:
    return Chunk(
        text=text,
        source=source,
        chunk_index=idx,
        char_start=idx * 100,
        char_end=idx * 100 + len(text),
    )


def test_bm25_finds_exact_term_match(tmp_path: Path):
    idx = BM25Index(persist_path=tmp_path / "bm25.jsonl")
    idx.add(
        [
            _chunk(0, "Acme refunds within 30 days of purchase."),
            _chunk(1, "Bananas grow in tropical climates."),
            _chunk(2, "Our shipping window is 3 to 5 business days."),
        ]
    )
    hits = idx.query("refunds purchase", top_k=3)
    assert hits, "expected a hit for query containing 'refunds' and 'purchase'"
    assert "refunds" in hits[0].text.lower()


def test_bm25_returns_nothing_when_no_token_overlap(tmp_path: Path):
    idx = BM25Index(persist_path=tmp_path / "bm25.jsonl")
    idx.add([_chunk(0, "Acme refunds within 30 days of purchase.")])
    # No shared tokens — should return no hits, not a spurious zero-score hit.
    assert idx.query("rocketry astrophysics", top_k=3) == []


def test_bm25_persists_across_instances(tmp_path: Path):
    p = tmp_path / "bm25.jsonl"
    idx1 = BM25Index(persist_path=p)
    idx1.add([_chunk(0, "Acme makes Forge, Gear, and Lens.")])
    idx2 = BM25Index(persist_path=p)
    assert idx2.count() == 1
    hits = idx2.query("Forge", top_k=1)
    assert hits and "Forge" in hits[0].text


def test_bm25_dedupes_on_chunk_id(tmp_path: Path):
    idx = BM25Index(persist_path=tmp_path / "bm25.jsonl")
    c = _chunk(0, "Hello world")
    idx.add([c])
    idx.add([c])  # same chunk_id; should be a no-op
    assert idx.count() == 1


def test_bm25_reset_clears_index(tmp_path: Path):
    idx = BM25Index(persist_path=tmp_path / "bm25.jsonl")
    idx.add([_chunk(0, "anything")])
    idx.reset()
    assert idx.count() == 0
    assert idx.query("anything", top_k=3) == []
